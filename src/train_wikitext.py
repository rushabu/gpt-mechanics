"""
Phase 3, Step 2: train the scaled-up Transformer on WikiText-2.

Spec config: 6 layers, 8 heads, 512 dim, 1024 context.
Trains for up to `--epochs` epochs (default 50) or until validation loss
stops improving (early stopping with patience), logging train loss, val
loss, and val perplexity every epoch, and saving the best checkpoint by
validation loss.

--- Memory notes (read this if you hit CUDA OOM on a T4) ---
Raw WikiText-2 (min_freq=1) has ~76,000 unique whitespace-split tokens.
With batch_size=32 and block_size=1024, the final logits tensor alone is
(32, 1024, 76000) floats ≈ 9.4 GiB — before any attention/FFN activations
or optimizer state. Two independent levers fix this:
  1. `min_freq` (default 3 here, was implicitly 1 before): thresholds out
     rare tokens into <unk>, shrinking the vocab (and therefore the tied
     embedding + logits tensor, the single biggest memory consumer) by
     roughly 2-3x on WikiText-2.
  2. `grad_accum_steps`: keeps the *effective* batch size the same while
     only holding a smaller micro-batch's activations in memory at once.
  3. `use_amp`: fp16 mixed precision (via autocast + GradScaler) roughly
     halves activation memory on top of the above. bf16 is intentionally
     NOT used here — Turing-generation GPUs like the T4 lack native bf16
     Tensor Core support, so fp16 is the correct choice on that hardware.

Usage:
    python3 train_wikitext.py                          # full spec run
    python3 train_wikitext.py --quick                   # fast smoke test
    python3 train_wikitext.py --fallback_tiny            # no internet needed (placeholder data only!)
    python3 train_wikitext.py --batch_size 8 --grad_accum_steps 4 --use_amp   # T4-safe full run
"""
import argparse
import math
import time

import torch

from gpt_model import GPTModel
from wikitext_data import prepare_wikitext2, get_batch


def steps_per_epoch(data_len, block_size, batch_size):
    """One 'epoch' = enough random batches to cover ~the whole training set once."""
    return max(1, data_len // (block_size * batch_size))


def get_lr(step, warmup_steps, max_steps, lr_max, lr_min):
    if step < warmup_steps:
        return lr_max * (step + 1) / max(1, warmup_steps)
    if step > max_steps:
        return lr_min
    decay_ratio = (step - warmup_steps) / max(1, (max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return lr_min + coeff * (lr_max - lr_min)


@torch.no_grad()
def evaluate(model, data, block_size, batch_size, device, eval_batches=50):
    """Returns (mean_loss, perplexity) over `eval_batches` random batches."""
    model.eval()
    losses = torch.zeros(eval_batches)
    for i in range(eval_batches):
        x, y = get_batch(data, block_size, batch_size, device)
        _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    mean_loss = losses.mean().item()
    perplexity = math.exp(mean_loss)
    return mean_loss, perplexity


def train(
    embed_dim=512, num_heads=8, num_layers=6, block_size=1024, dropout=0.1,
    pos_encoding="learned", batch_size=8, grad_accum_steps=4, use_amp=False,
    epochs=50, warmup_steps=1000, lr_max=3e-4, lr_min=3e-5, grad_clip=1.0,
    patience=3, plateau_tol=1e-3, min_freq=3,
    eval_batches=50, device=None, fallback_tiny=False, local_dir=None,
    checkpoint_path="gpt_wikitext2_best.pt", seed=1337, log_fn=print,
):
    """
    Core training routine, factored out of __main__ so ablations.py can call
    it directly with different hyperparameters without subprocess overhead.

    batch_size is now the *micro*-batch (what actually sits in GPU memory at
    once); the effective batch size seen by the optimizer is
    batch_size * grad_accum_steps. Defaults (8 x 4 = 32) preserve the spec's
    effective batch size of 32 while fitting comfortably on a 16GB T4.

    Returns a dict of results: best_val_loss, best_val_ppl, history (list of
    per-epoch dicts), tokenizer, model (the *final*, not necessarily best,
    in-memory weights — the best checkpoint is what's saved to disk).
    """
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer, data = prepare_wikitext2(local_dir=local_dir, fallback_tiny=fallback_tiny, min_freq=min_freq)
    log_fn(f"vocab_size={tokenizer.vocab_size}  train_tokens={len(data['train'])}  "
           f"valid_tokens={len(data['valid'])}  test_tokens={len(data['test'])}  device={device}  "
           f"min_freq={min_freq}")

    model = GPTModel(tokenizer.vocab_size, embed_dim, num_heads, num_layers, block_size,
                      dropout=dropout, pos_encoding=pos_encoding).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    effective_batch = batch_size * grad_accum_steps
    log_fn(f"model params: {n_params/1e6:.2f}M  (layers={num_layers} heads={num_heads} "
           f"dim={embed_dim} context={block_size} pos_encoding={pos_encoding} dropout={dropout})")
    log_fn(f"micro_batch_size={batch_size}  grad_accum_steps={grad_accum_steps}  "
           f"effective_batch_size={effective_batch}  use_amp={use_amp}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device == "cuda"))

    spe = steps_per_epoch(len(data["train"]), block_size, effective_batch)
    max_steps = spe * epochs
    log_fn(f"steps_per_epoch={spe}  max_steps={max_steps}")

    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    plateau_count = 0
    history = []

    global_step = 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        epoch_losses = []
        for _ in range(spe):
            lr = get_lr(global_step, warmup_steps, max_steps, lr_max, lr_min)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum_steps):
                xb, yb = get_batch(data["train"], block_size, batch_size, device)
                with torch.amp.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                         dtype=torch.float16, enabled=(use_amp and device == "cuda")):
                    logits, loss = model(xb, yb)
                    loss = loss / grad_accum_steps
                scaler.scale(loss).backward()
                accum_loss += loss.item()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(accum_loss)
            global_step += 1

        train_loss = sum(epoch_losses) / len(epoch_losses)
        val_loss, val_ppl = evaluate(model, data["valid"], block_size, batch_size, device, eval_batches)
        elapsed = time.time() - t0

        log_fn(f"epoch {epoch:3d}/{epochs}: train_loss {train_loss:.4f}  "
               f"val_loss {val_loss:.4f}  val_ppl {val_ppl:.2f}  lr {lr:.2e}  "
               f"({elapsed:.1f}s elapsed)")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                         "val_ppl": val_ppl, "lr": lr, "elapsed_s": elapsed})

        if val_loss < best_val_loss - plateau_tol:
            best_val_loss = val_loss
            best_val_ppl = val_ppl
            plateau_count = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": dict(embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers,
                                block_size=block_size, dropout=dropout, pos_encoding=pos_encoding,
                                vocab_size=tokenizer.vocab_size, min_freq=min_freq),
                "vocab": tokenizer.stoi,
                "epoch": epoch, "val_loss": val_loss, "val_ppl": val_ppl,
            }, checkpoint_path)
        else:
            plateau_count += 1

        if plateau_count >= patience:
            log_fn(f"Validation loss plateaued for {patience} epochs — stopping early at epoch {epoch}.")
            break

    return {
        "best_val_loss": best_val_loss,
        "best_val_ppl": best_val_ppl,
        "history": history,
        "tokenizer": tokenizer,
        "data": data,
        "model": model,
        "checkpoint_path": checkpoint_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos_encoding", choices=["learned", "sinusoidal"], default="learned")
    parser.add_argument("--batch_size", type=int, default=8,
                         help="Micro-batch size actually held in GPU memory at once.")
    parser.add_argument("--grad_accum_steps", type=int, default=4,
                         help="Effective batch size = batch_size * grad_accum_steps.")
    parser.add_argument("--use_amp", action="store_true",
                         help="fp16 mixed precision (recommended on T4/V100; roughly halves activation memory).")
    parser.add_argument("--min_freq", type=int, default=3,
                         help="Drop tokens seen fewer than this many times in training data into <unk>. "
                              "Directly controls vocab size, which dominates memory use at this scale.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--fallback_tiny", action="store_true",
                         help="Use a tiny built-in placeholder corpus if WikiText-2 can't be downloaded "
                              "(smoke-testing only — not meaningful results).")
    parser.add_argument("--local_dir", type=str, default=None,
                         help="Directory with pre-downloaded wiki.{train,valid,test}.tokens files.")
    parser.add_argument("--quick", action="store_true",
                         help="Fast smoke-test preset: tiny model, few epochs, tiny fallback data.")
    args = parser.parse_args()

    if args.quick:
        result = train(embed_dim=32, num_heads=4, num_layers=2, block_size=32, dropout=0.1,
                        pos_encoding=args.pos_encoding, batch_size=4, grad_accum_steps=1, use_amp=False,
                        epochs=3, warmup_steps=5, patience=5, eval_batches=5, min_freq=1,
                        fallback_tiny=True, checkpoint_path="gpt_wikitext2_quicktest.pt")
    else:
        result = train(embed_dim=args.embed_dim, num_heads=args.num_heads, num_layers=args.num_layers,
                        block_size=args.block_size, dropout=args.dropout, pos_encoding=args.pos_encoding,
                        batch_size=args.batch_size, grad_accum_steps=args.grad_accum_steps, use_amp=args.use_amp,
                        epochs=args.epochs, warmup_steps=args.warmup_steps, patience=args.patience,
                        min_freq=args.min_freq, fallback_tiny=args.fallback_tiny, local_dir=args.local_dir)

    print(f"\nBest val loss: {result['best_val_loss']:.4f}  Best val perplexity: {result['best_val_ppl']:.2f}")
    print(f"Checkpoint saved to: {result['checkpoint_path']}")
