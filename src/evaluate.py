"""
Phase 3, Step 3: evaluation.
  - Perplexity on the test set (exp of mean cross-entropy loss).
  - Per-token accuracy (fraction of positions where argmax(logits) == target).
  - Sample generations at temperatures 0.5, 0.8, 1.0, 1.2.

Usage:
    python3 evaluate.py --checkpoint gpt_wikitext2_best.pt
    python3 evaluate.py --checkpoint gpt_wikitext2_quicktest.pt --fallback_tiny --prompt "The"
"""
import argparse
import math

import torch

from gpt_model import GPTModel
from wikitext_data import WordTokenizer, load_and_encode_with_tokenizer, get_batch


@torch.no_grad()
def compute_perplexity_and_accuracy(model, data, block_size, batch_size, device, num_batches=100):
    """
    Perplexity: exp(mean cross-entropy loss over the test set).
    Lower is better; it can be read as "the model is, on average, as
    confused as if it had to guess uniformly among `perplexity` options
    at each step." A perplexity of 1 would be a perfect (memorized) model;
    a perplexity equal to vocab_size is exactly as good as random guessing.

    Per-token accuracy: fraction of positions where the model's single most
    likely token (argmax) exactly matches the true next token. This is a
    much stricter, more intuitive metric than perplexity but ignores how
    confident/close the wrong guesses were.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    for _ in range(num_batches):
        x, y = get_batch(data, block_size, batch_size, device)
        logits, loss = model(x, y)
        total_loss += loss.item()

        preds = logits.argmax(dim=-1)          # (B, T)
        total_correct += (preds == y).sum().item()
        total_tokens += y.numel()

    mean_loss = total_loss / num_batches
    perplexity = math.exp(mean_loss)
    accuracy = total_correct / total_tokens
    return {"loss": mean_loss, "perplexity": perplexity, "accuracy": accuracy}


@torch.no_grad()
def generate_at_temperatures(model, tokenizer, prompt_tokens, device, temperatures=(0.5, 0.8, 1.0, 1.2),
                              max_new_tokens=50, top_k=None):
    """
    Generates continuations of the same prompt at several temperatures so
    you can directly see the tradeoff: low temperature -> more repetitive/
    conservative but more locally coherent; high temperature -> more varied
    but more prone to nonsensical token choices.
    """
    context = torch.tensor([tokenizer.encode(prompt_tokens)], dtype=torch.long, device=device)
    outputs = {}
    for temp in temperatures:
        out = model.generate(context, max_new_tokens=max_new_tokens, temperature=temp, top_k=top_k)
        outputs[temp] = tokenizer.decode(out[0].tolist())
    return outputs


def load_checkpoint(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["config"]
    model = GPTModel(cfg["vocab_size"], cfg["embed_dim"], cfg["num_heads"], cfg["num_layers"],
                      cfg["block_size"], dropout=cfg.get("dropout", 0.0),
                      pos_encoding=cfg.get("pos_encoding", "learned")).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="The")
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--num_eval_batches", type=int, default=100)
    parser.add_argument("--fallback_tiny", action="store_true")
    parser.add_argument("--local_dir", type=str, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt["config"]
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch')}, config: {cfg}")

    # Reconstruct the tokenizer from the checkpoint's exact saved vocab, rather
    # than rebuilding a fresh vocabulary from raw text. Rebuilding it here would
    # silently produce a *different* vocab (and therefore mismatched token IDs)
    # if `min_freq` or the training data differs at all from what training used.
    tokenizer = WordTokenizer.from_vocab(ckpt["vocab"])
    data = load_and_encode_with_tokenizer(tokenizer, local_dir=args.local_dir, fallback_tiny=args.fallback_tiny)

    metrics = compute_perplexity_and_accuracy(
        model, data["test"], cfg["block_size"], batch_size=16, device=device,
        num_batches=args.num_eval_batches,
    )
    print(f"\nTest set:  loss={metrics['loss']:.4f}  perplexity={metrics['perplexity']:.2f}  "
          f"per-token accuracy={metrics['accuracy']*100:.2f}%")

    prompt_tokens = args.prompt.split()
    outputs = generate_at_temperatures(model, tokenizer, prompt_tokens, device,
                                        max_new_tokens=args.max_new_tokens)
    print("\n--- generations at different temperatures ---")
    for temp, text in outputs.items():
        print(f"\n[temperature={temp}]\n{text}")
