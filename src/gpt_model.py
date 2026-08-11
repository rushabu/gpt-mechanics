"""
GPTModel: token + positional embeddings -> N TransformerBlocks -> final LN
-> linear head, with the head's weight tied to the token embedding weight.

Supports two kinds of positional encoding (see `pos_encoding` arg), used for
the Phase 4 ablation comparing them:
  - "learned":    a standard trainable nn.Embedding over positions (GPT-2 style).
  - "sinusoidal": the fixed, non-trainable sin/cos scheme from the original
                  "Attention Is All You Need" paper (section 3.5).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from block import TransformerBlock


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed (non-trainable) sinusoidal positional encoding, as in
    "Attention Is All You Need" section 3.5:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    Precomputed once for max_len positions and stored as a buffer (so it
    moves with .to(device) but is never updated by the optimizer).
    """
    def __init__(self, embed_dim, max_len):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)  # (max_len, embed_dim)

    def forward(self, T, device):
        return self.pe[:T].to(device)


class GPTModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, block_size,
                 dropout=0.0, pos_encoding="learned"):
        super().__init__()
        assert pos_encoding in ("learned", "sinusoidal"), \
            f"pos_encoding must be 'learned' or 'sinusoidal', got {pos_encoding!r}"
        self.block_size = block_size
        self.pos_encoding_type = pos_encoding

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        if pos_encoding == "learned":
            self.position_embedding = nn.Embedding(block_size, embed_dim)
        else:
            self.position_embedding = SinusoidalPositionalEncoding(embed_dim, block_size)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, block_size, dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

        # Weight tying: token_embedding.weight is (vocab_size, embed_dim),
        # head.weight is also (vocab_size, embed_dim) for nn.Linear(embed_dim, vocab_size).
        # Sharing them cuts parameter count and is standard GPT-2 practice.
        self.token_embedding.weight = self.head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, f"sequence length {T} exceeds block_size {self.block_size}"

        tok_emb = self.token_embedding(idx)                 # (B, T, C)
        if self.pos_encoding_type == "learned":
            pos = torch.arange(T, device=idx.device)
            pos_emb = self.position_embedding(pos)           # (T, C)
        else:
            pos_emb = self.position_embedding(T, idx.device)  # (T, C)
        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)                                 # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, greedy=False):
        """
        idx: (B, T) tensor of token ids to condition on.
        temperature: >0, lower = more confident/deterministic, higher = more random.
        top_k: if set, only sample from the top_k most likely tokens at each step.
        greedy: if True, always take the argmax instead of sampling (temperature/top_k ignored).
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]   # crop context to block_size
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]              # only need the last time step

            if greedy:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
                idx = torch.cat((idx, idx_next), dim=1)
                continue

            logits = logits / max(temperature, 1e-8)

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


if __name__ == "__main__":
    vocab_size, B, T, C = 65, 2, 32, 64
    idx = torch.randint(0, vocab_size, (B, T))

    model = GPTModel(vocab_size, embed_dim=C, num_heads=4, num_layers=2, block_size=T)

    logits, loss = model(idx)
    print("forward logits shape:", logits.shape)
    assert logits.shape == (B, T, vocab_size)
    assert loss is None
    print("OK: forward pass shape correct, loss is None without targets.")

    assert model.token_embedding.weight is model.head.weight
    print("OK: token embedding and head weights are tied.")

    logits, loss = model(idx, targets=idx)
    print("loss with random targets:", loss.item())

    out = model.generate(idx[:1, :4], max_new_tokens=1)
    print("generate one token: ", idx[:1, :4].tolist(), "->", out.tolist())
    assert out.shape == (1, 5)
    print("OK: generate produced exactly one new token.")
