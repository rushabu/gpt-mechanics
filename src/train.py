"""
Training loop: tinyshakespeare, char-level, AdamW, warmup+cosine decay LR,
gradient clipping (max norm 1.0).

Spec config: 4 layers, 4 heads, 256 dim, 512 context.
"""
import math
import argparse
import torch

from gpt_model import GPTModel
from data_utils import load_tinyshakespeare, CharTokenizer, get_batch

# ---------------- config ----------------
EMBED_DIM = 256
NUM_HEADS = 4
NUM_LAYERS = 4
BLOCK_SIZE = 512
DROPOUT = 0.1
BATCH_SIZE = 32

MAX_STEPS = 5000
WARMUP_STEPS = 100
LR_MAX = 3e-4
LR_MIN = 3e-5
GRAD_CLIP = 1.0

EVAL_INTERVAL = 500
EVAL_ITERS = 50

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_lr(step):
    """Linear warmup for WARMUP_STEPS, then cosine decay down to LR_MIN."""
    if step < WARMUP_STEPS:
        return LR_MAX * (step + 1) / WARMUP_STEPS
    if step > MAX_STEPS:
        return LR_MIN
    decay_ratio = (step - WARMUP_STEPS) / max(1, (MAX_STEPS - WARMUP_STEPS))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
    return LR_MIN + coeff * (LR_MAX - LR_MIN)


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    model.eval()
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for i in range(EVAL_ITERS):
            x, y = get_batch(data, BLOCK_SIZE, BATCH_SIZE, DEVICE)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main(max_steps=MAX_STEPS, eval_interval=EVAL_INTERVAL, plateau_patience=3, plateau_tol=1e-3):
    torch.manual_seed(1337)

    text = load_tinyshakespeare()
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"dataset: {len(data)} chars, vocab_size={tokenizer.vocab_size}, device={DEVICE}")

    model = GPTModel(tokenizer.vocab_size, EMBED_DIM, NUM_HEADS, NUM_LAYERS, BLOCK_SIZE, DROPOUT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_MAX, betas=(0.9, 0.95), weight_decay=0.1)

    val_history = []
    best_val = float("inf")
    plateau_count = 0

    for step in range(max_steps):
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        xb, yb = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE, DEVICE)
        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        if step % eval_interval == 0 or step == max_steps - 1:
            losses = estimate_loss(model, train_data, val_data)
            print(f"step {step:5d}: train {losses['train']:.4f}  val {losses['val']:.4f}  "
                  f"lr {lr:.2e}  grad_norm {grad_norm:.3f}")

            # simple plateau detection: stop early if val loss stops improving
            val_history.append(losses["val"])
            if losses["val"] < best_val - plateau_tol:
                best_val = losses["val"]
                plateau_count = 0
            else:
                plateau_count += 1
            if plateau_count >= plateau_patience:
                print(f"Validation loss plateaued for {plateau_patience} evals — stopping early at step {step}.")
                break

    torch.save({"model": model.state_dict(), "tokenizer_chars": sorted(tokenizer.stoi.keys())},
               "gpt_shakespeare.pt")
    print("Saved checkpoint to gpt_shakespeare.pt")

    context = torch.tensor([tokenizer.encode("The meaning of life is")], dtype=torch.long, device=DEVICE)
    out = model.generate(context, max_new_tokens=100, temperature=0.8, top_k=40)
    print("\n--- sample generation ---")
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_steps", type=int, default=MAX_STEPS)
    parser.add_argument("--eval_interval", type=int, default=EVAL_INTERVAL)
    args = parser.parse_args()
    main(max_steps=args.max_steps, eval_interval=args.eval_interval)
