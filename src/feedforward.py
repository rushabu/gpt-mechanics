"""
Position-wise FeedForward network.

Spec: two linear layers, ReLU, LayerNorm BEFORE and AFTER, dropout,
inner dimension = 4x embed_dim.

Note: this puts LayerNorm both inside FeedForward *and* (in block.py) as a
pre-norm around the attention sub-layer. That's slightly non-standard
(the usual GPT block applies exactly one LN before each sub-layer, not two
around the FFN), but it's implemented literally as specified. See the
docstring in block.py for how the two modules compose.
"""
import torch
import torch.nn as nn


class FeedForward(nn.Module):
    def __init__(self, embed_dim, dropout=0.0):
        super().__init__()
        inner_dim = 4 * embed_dim

        self.ln_in = nn.LayerNorm(embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, inner_dim),
            nn.ReLU(),
            nn.Linear(inner_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.ln_out = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.ln_in(x)
        x = self.net(x)
        x = self.ln_out(x)
        return x


if __name__ == "__main__":
    B, T, C = 4, 16, 64
    x = torch.randn(B, T, C)
    ff = FeedForward(embed_dim=C)
    out = ff(x)
    print("input shape: ", x.shape)
    print("output shape:", out.shape)
    assert out.shape == x.shape
    print("OK: output shape matches input shape.")
