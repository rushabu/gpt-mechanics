"""
Phase 4: ablation studies.

Each ablation category trains one model per listed variant, from scratch,
on identical data with identical epoch count, and records final validation
perplexity. Also trains the trigram and LSTM baselines for comparison.

Results are written to `ablation_results.csv` (append mode) and printed as
a summary table at the end.

Shares the same memory-safety levers as train_wikitext.py (see the notes at
the top of that file): `min_freq` shrinks the vocab (biggest memory win),
`grad_accum_steps` keeps the effective batch size while lowering the
per-step memory footprint, `use_amp` (fp16, correct choice on T4/V100)
roughly halves activation memory on top of that.

Usage:
    python3 ablations.py --quick            # fast smoke test, tiny fallback data
    python3 ablations.py --epochs 50         # full spec run (needs real internet + GPU time)
    python3 ablations.py --epochs 50 --only depth heads   # run a subset of categories
    python3 ablations.py --epochs 50 --batch_size 8 --grad_accum_steps 4 --use_amp   # T4-safe
"""
import argparse
import csv
import math
import os
import time

import torch

from gpt_model import GPTModel
from baselines import TrigramLM, LSTMLanguageModel
from wikitext_data import prepare_wikitext2, get_batch
from train_wikitext import get_lr, evaluate, steps_per_epoch

RESULTS_CSV = "ablation_results.csv"

# Base config every ablation variant starts from; each category overrides
# exactly one field per Phase 4's "change one variable each time" spec.
BASE_CONFIG = dict(
    embed_dim=512, num_heads=8, num_layers=6, block_size=1024,
    dropout=0.1, pos_encoding="learned", warmup_steps=1000,
)


ABLATION_GRID = {
    "depth":          [{"num_layers": 2}, {"num_layers": 4}, {"num_layers": 6}],
    "heads":          [{"num_heads": 4}, {"num_heads": 8}, {"num_heads": 16}],
    "pos_encoding":   [{"pos_encoding": "sinusoidal"}, {"pos_encoding": "learned"}],
    "dropout":        [{"dropout": 0.0}, {"dropout": 0.1}, {"dropout": 0.2}],
    "warmup_steps":   [{"warmup_steps": 0}, {"warmup_steps": 100}, {"warmup_steps": 1000}],
}


def _append_result(row, csv_path=RESULTS_CSV):
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def train_transformer_variant(name, overrides, tokenizer, data, epochs, batch_size,
                                grad_accum_steps, use_amp, grad_clip, patience,
                                eval_batches, device, log_fn=print):
    cfg = {**BASE_CONFIG, **overrides}
    torch.manual_seed(1337)

    model = GPTModel(tokenizer.vocab_size, cfg["embed_dim"], cfg["num_heads"], cfg["num_layers"],
                      cfg["block_size"], dropout=cfg["dropout"], pos_encoding=cfg["pos_encoding"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device == "cuda"))

    effective_batch = batch_size * grad_accum_steps
    spe = steps_per_epoch(len(data["train"]), cfg["block_size"], effective_batch)
    max_steps = spe * epochs

    best_val_loss, best_val_ppl = float("inf"), float("inf")
    plateau_count = 0
    global_step = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        for _ in range(spe):
            lr = get_lr(global_step, cfg["warmup_steps"], max_steps, 3e-4, 3e-5)
            for g in optimizer.param_groups:
                g["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            for _ in range(grad_accum_steps):
                xb, yb = get_batch(data["train"], cfg["block_size"], batch_size, device)
                with torch.amp.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                         dtype=torch.float16, enabled=(use_amp and device == "cuda")):
                    logits, loss = model(xb, yb)
                    loss = loss / grad_accum_steps
                scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1

        val_loss, val_ppl = evaluate(model, data["valid"], cfg["block_size"], batch_size, device, eval_batches)
        if val_loss < best_val_loss - 1e-3:
            best_val_loss, best_val_ppl = val_loss, val_ppl
            plateau_count = 0
        else:
            plateau_count += 1
        if plateau_count >= patience:
            break

    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    log_fn(f"  [{name}] {overrides} -> best_val_ppl={best_val_ppl:.2f}  "
           f"({n_params/1e6:.2f}M params, {elapsed:.1f}s)")
    return {"category": name, "override": str(overrides), "val_loss": best_val_loss,
            "val_ppl": best_val_ppl, "params_M": n_params / 1e6, "seconds": elapsed}


def run_ablations(categories, tokenizer, data, epochs=50, batch_size=8, grad_accum_steps=4,
                   use_amp=False, grad_clip=1.0, patience=3, eval_batches=50, device=None, log_fn=print):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for category in categories:
        variants = ABLATION_GRID[category]
        log_fn(f"\n=== Ablation: {category} ===")
        for variant in variants:
            row = train_transformer_variant(category, variant, tokenizer, data, epochs, batch_size,
                                             grad_accum_steps, use_amp, grad_clip, patience,
                                             eval_batches, device, log_fn)
            _append_result(row)
            results.append(row)
    return results


def run_baselines(tokenizer, data, epochs, batch_size, block_size, device, log_fn=print):
    """Baselines are small enough (LSTM: a few M params) that grad accumulation /
    mixed precision aren't needed here even at the full spec's block_size."""
    results = []
    log_fn("\n=== Baseline: trigram ===")
    trigram = TrigramLM(vocab_size=tokenizer.vocab_size, k=0.01)
    trigram.fit(data["train"])
    ppl = trigram.perplexity(data["test"])
    log_fn(f"  trigram test perplexity: {ppl:.2f}")
    row = {"category": "baseline", "override": "trigram", "val_loss": math.log(ppl),
           "val_ppl": ppl, "params_M": 0.0, "seconds": 0.0}
    _append_result(row)
    results.append(row)

    log_fn("\n=== Baseline: LSTM ===")
    torch.manual_seed(1337)
    lstm = LSTMLanguageModel(tokenizer.vocab_size, embed_dim=512, hidden_dim=512,
                              num_layers=2, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(lstm.parameters(), lr=3e-4, weight_decay=0.1)
    spe = steps_per_epoch(len(data["train"]), block_size, batch_size)
    t0 = time.time()
    best_val_loss, best_val_ppl, plateau_count = float("inf"), float("inf"), 0
    for epoch in range(1, epochs + 1):
        for _ in range(spe):
            xb, yb = get_batch(data["train"], block_size, batch_size, device)
            logits, loss = lstm(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lstm.parameters(), 1.0)
            optimizer.step()
        val_loss, val_ppl = evaluate(lstm, data["valid"], block_size, batch_size, device, 50)
        if val_loss < best_val_loss - 1e-3:
            best_val_loss, best_val_ppl, plateau_count = val_loss, val_ppl, 0
        else:
            plateau_count += 1
        if plateau_count >= 3:
            break
    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in lstm.parameters())
    log_fn(f"  LSTM best val perplexity: {best_val_ppl:.2f}  ({n_params/1e6:.2f}M params, {elapsed:.1f}s)")
    row = {"category": "baseline", "override": "lstm", "val_loss": best_val_loss,
           "val_ppl": best_val_ppl, "params_M": n_params / 1e6, "seconds": elapsed}
    _append_result(row)
    results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8,
                         help="Micro-batch size actually held in GPU memory at once.")
    parser.add_argument("--grad_accum_steps", type=int, default=4,
                         help="Effective batch size = batch_size * grad_accum_steps.")
    parser.add_argument("--use_amp", action="store_true",
                         help="fp16 mixed precision (recommended on T4/V100).")
    parser.add_argument("--min_freq", type=int, default=3,
                         help="Drop tokens seen fewer than this many times into <unk> — "
                              "directly controls vocab size, the dominant memory cost at this scale.")
    parser.add_argument("--eval_batches", type=int, default=50)
    parser.add_argument("--only", nargs="*", default=list(ABLATION_GRID.keys()),
                         help="Subset of ablation categories to run.")
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--fallback_tiny", action="store_true")
    parser.add_argument("--local_dir", type=str, default=None)
    parser.add_argument("--quick", action="store_true",
                         help="Fast smoke-test preset: tiny model/data/epochs.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.quick:
        BASE_CONFIG.update(embed_dim=16, block_size=16)
        tokenizer, data = prepare_wikitext2(fallback_tiny=True, min_freq=1)
        run_ablations(["depth", "pos_encoding"], tokenizer, data, epochs=2, batch_size=4,
                       grad_accum_steps=1, use_amp=False, eval_batches=3, device=device)
        run_baselines(tokenizer, data, epochs=2, batch_size=4, block_size=16, device=device)
    else:
        tokenizer, data = prepare_wikitext2(local_dir=args.local_dir, fallback_tiny=args.fallback_tiny,
                                             min_freq=args.min_freq)
        run_ablations(args.only, tokenizer, data, epochs=args.epochs, batch_size=args.batch_size,
                       grad_accum_steps=args.grad_accum_steps, use_amp=args.use_amp,
                       eval_batches=args.eval_batches, device=device)
        if not args.skip_baselines:
            run_baselines(tokenizer, data, epochs=args.epochs, batch_size=args.batch_size,
                           block_size=BASE_CONFIG["block_size"], device=device)

    print(f"\nAll results appended to {RESULTS_CSV}")
