"""
Multi-head causal self-attention, implemented from scratch using only
nn.Linear, torch.matmul, and F.softmax (no nn.MultiheadAttention).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, block_size, dropout=0.0, bias=False):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Single combined projection for Q, K, V (one matmul instead of three).
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        # Output projection applied after heads are concatenated back together.
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask: lower-triangular, precomputed once, stored as a buffer
        # (moves with .to(device) but is not a trainable parameter).
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        assert C == self.embed_dim, f"input dim {C} != embed_dim {self.embed_dim}"

        qkv = self.qkv_proj(x)                     # (B, T, 3*C)
        q, k, v = qkv.split(self.embed_dim, dim=2)  # each (B, T, C)

        # Split channels into heads: (B, T, C) -> (B, num_heads, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (B, nh, T, T)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Apply causal mask: forbid attending to future positions.
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        out = torch.matmul(att, v)   # (B, nh, T, head_dim)

        # Merge heads back together: (B, nh, T, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        out = self.out_proj(out)
        out = self.resid_dropout(out)
        return out


if __name__ == "__main__":
    B, T, C, nh = 4, 16, 64, 4
    x = torch.randn(B, T, C)
    attn = MultiHeadAttention(embed_dim=C, num_heads=nh, block_size=T)
    out = attn(x)
    print("input shape: ", x.shape)
    print("output shape:", out.shape)
    assert out.shape == x.shape
    print("OK: output shape matches input shape.")
