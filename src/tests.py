"""
Consolidated test suite. Run with: python3 tests.py
"""
import torch
from attention import MultiHeadAttention
from feedforward import FeedForward
from block import TransformerBlock
from gpt_model import GPTModel


def test_attention_shape():
    B, T, C = 2, 16, 64
    x = torch.randn(B, T, C)
    attn = MultiHeadAttention(embed_dim=C, num_heads=4, block_size=T)
    out = attn(x)
    assert out.shape == x.shape, f"{out.shape} != {x.shape}"
    print("MultiHeadAttention shape test passed:", out.shape)


def test_causal_mask_actually_masks():
    """Changing a future token must NOT change an earlier position's output."""
    B, T, C = 1, 8, 32
    torch.manual_seed(0)
    x = torch.randn(B, T, C)
    attn = MultiHeadAttention(embed_dim=C, num_heads=4, block_size=T)
    attn.eval()

    out1 = attn(x)
    x2 = x.clone()
    x2[:, -1, :] += 100.0  # perturb only the LAST (future-most) token
    out2 = attn(x2)

    # positions 0..T-2 should be identical; only the last position may differ
    assert torch.allclose(out1[:, :-1, :], out2[:, :-1, :], atol=1e-5), \
        "Causal mask is leaking future information into earlier positions!"
    print("Causal mask test passed: earlier positions unaffected by future tokens.")


def test_feedforward_shape():
    B, T, C = 2, 16, 64
    x = torch.randn(B, T, C)
    ff = FeedForward(embed_dim=C)
    out = ff(x)
    assert out.shape == x.shape
    print("FeedForward shape test passed:", out.shape)


def test_block_backward():
    B, T, C = 2, 16, 64
    x = torch.randn(B, T, C, requires_grad=True)
    block = TransformerBlock(embed_dim=C, num_heads=4, block_size=T)
    out = block(x)
    loss = out.sum()
    loss.backward()

    grad_norm = x.grad.norm().item()
    assert not torch.isnan(x.grad).any(), "NaN gradients!"
    assert grad_norm > 1e-8, "Gradient vanished"
    assert grad_norm < 1e4, f"Gradient exploded: {grad_norm}"

    for name, p in block.named_parameters():
        assert p.grad is not None, f"{name} has no gradient"
        assert not torch.isnan(p.grad).any(), f"{name} has NaN gradient"

    print(f"TransformerBlock backward test passed. input grad norm = {grad_norm:.4f}")


def test_model_forward_shape():
    vocab_size, B, T, C = 65, 2, 32, 64
    idx = torch.randint(0, vocab_size, (B, T))
    model = GPTModel(vocab_size, embed_dim=C, num_heads=4, num_layers=2, block_size=T)
    logits, loss = model(idx)
    assert logits.shape == (B, T, vocab_size)
    assert loss is None
    print("GPTModel forward shape test passed:", logits.shape)


def test_model_generate_variants():
    vocab_size, B, T = 65, 1, 8
    idx = torch.randint(0, vocab_size, (B, T))
    model = GPTModel(vocab_size, embed_dim=32, num_heads=4, num_layers=2, block_size=32)

    out_sample = model.generate(idx, max_new_tokens=5)
    assert out_sample.shape == (B, T + 5)

    out_greedy = model.generate(idx, max_new_tokens=5, greedy=True)
    assert out_greedy.shape == (B, T + 5)

    out_topk = model.generate(idx, max_new_tokens=5, temperature=0.7, top_k=10)
    assert out_topk.shape == (B, T + 5)

    print("Generate test passed (sampling, greedy, top-k + temperature).")


def test_weight_tying():
    model = GPTModel(vocab_size=65, embed_dim=32, num_heads=4, num_layers=2, block_size=16)
    assert model.token_embedding.weight is model.head.weight
    print("Weight tying test passed.")


def test_block_size_overflow_raises():
    model = GPTModel(vocab_size=65, embed_dim=32, num_heads=4, num_layers=2, block_size=8)
    too_long = torch.randint(0, 65, (1, 9))
    try:
        model(too_long)
        raised = False
    except AssertionError:
        raised = True
    assert raised, "Model should reject sequences longer than block_size"
    print("Block-size overflow guard test passed.")


if __name__ == "__main__":
    test_attention_shape()
    test_causal_mask_actually_masks()
    test_feedforward_shape()
    test_block_backward()
    test_model_forward_shape()
    test_model_generate_variants()
    test_weight_tying()
    test_block_size_overflow_raises()
    print("\nAll tests passed!")
