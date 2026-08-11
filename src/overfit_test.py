"""
Overfit test: train on a single fixed batch of 32 for 100 steps.
Loss must drop to near zero. If it doesn't, something structural is wrong
(causal mask leaking future info the wrong way, broken gradient flow,
bad init, LR too low, etc.) — this is the fastest possible "does the
whole pipeline actually work" check before spending time on real training.
"""
import torch
from gpt_model import GPTModel
from data_utils import load_tinyshakespeare, CharTokenizer, get_batch


def run_overfit_test(threshold=0.1, steps=100, verbose=True):
    torch.manual_seed(0)
    text = load_tinyshakespeare()
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    block_size = 64
    batch_size = 32

    model = GPTModel(
        tokenizer.vocab_size, embed_dim=128, num_heads=4,
        num_layers=4, block_size=block_size, dropout=0.0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # a single, fixed batch — reused every step
    xb, yb = get_batch(data, block_size, batch_size, device)

    loss = None
    for step in range(steps):
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if verbose and (step % 10 == 0 or step == steps - 1):
            print(f"step {step:3d}: loss {loss.item():.4f}")

    final_loss = loss.item()
    if final_loss < threshold:
        print(f"\nOverfit test PASSED — final loss {final_loss:.4f} < {threshold}. "
              f"Model can memorize a single batch; pipeline is sound.")
    else:
        print(f"\nOverfit test FAILED — final loss {final_loss:.4f} >= {threshold}. "
              f"Debug checklist: causal mask correctness, learning rate, "
              f"gradient norms (check for vanishing/exploding), weight init.")
    return final_loss


if __name__ == "__main__":
    final_loss = run_overfit_test()
    assert final_loss < 0.1, f"overfit test failed: final loss {final_loss:.4f}"
