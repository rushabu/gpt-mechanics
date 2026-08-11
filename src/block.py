"""
TransformerBlock: LayerNorm -> Attention -> Residual -> FFN -> Residual,
using Pre-LayerNorm.

Composition note: FeedForward (see feedforward.py) already wraps itself in
LayerNorm on both sides, so this block does NOT add a second pre-FFN LayerNorm
on top of it (that would be a redundant third/fourth norm). It does add the
standard pre-attention LayerNorm (ln1), matching "Pre-LayerNorm" for the
attention branch, and lets FeedForward own its own normalization for the FFN
branch. If you want the more conventional GPT-2-style block (exactly one LN
before each sub-layer, none inside FeedForward), swap FeedForward for a plain
Linear-ReLU-Linear-Dropout module and add a ln2 here instead.
"""
import torch
import torch.nn as nn

from attention import MultiHeadAttention
from feedforward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, block_size, dropout)
        self.ffn = FeedForward(embed_dim, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # attention branch, pre-norm + residual
        x = x + self.ffn(x)              # FFN branch (self-normalizing) + residual
        return x


if __name__ == "__main__":
    B, T, C, nh = 4, 16, 64, 4
    x = torch.randn(B, T, C, requires_grad=True)
    block = TransformerBlock(embed_dim=C, num_heads=nh, block_size=T)

    out = block(x)
    print("input shape: ", x.shape)
    print("output shape:", out.shape)
    assert out.shape == x.shape

    # backward pass / gradient flow check
    loss = out.sum()
    loss.backward()

    grad_norm = x.grad.norm().item()
    print(f"input grad norm: {grad_norm:.4f}")
    assert not torch.isnan(x.grad).any(), "NaN gradient on input!"
    assert grad_norm > 1e-8, "Gradient vanished!"
    assert grad_norm < 1e4, "Gradient exploded!"

    for name, p in block.named_parameters():
        assert p.grad is not None, f"{name} got no gradient"
        assert not torch.isnan(p.grad).any(), f"{name} has NaN gradient"
        assert not torch.isinf(p.grad).any(), f"{name} has Inf gradient"

    print("OK: gradients flow through the block without exploding or vanishing.")
