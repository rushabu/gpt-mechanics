"""
Two baselines to compare the Transformer against, per Phase 4 step 7:
  - TrigramLM: classic count-based n-gram model with add-k smoothing.
  - LSTMLanguageModel: an nn.LSTM-based neural baseline, trained the same
    way (next-token cross-entropy) as the Transformer for a fair comparison.
"""
import math
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Trigram baseline
# ---------------------------------------------------------------------------
class TrigramLM:
    """
    P(w3 | w1, w2) = (count(w1,w2,w3) + k) / (count(w1,w2) + k * vocab_size)

    Add-k (Laplace-style) smoothing avoids zero probabilities for unseen
    trigrams — without it, perplexity would be infinite the moment the test
    set contains any trigram never seen in training, which is guaranteed for
    any real corpus. k=1 is classic Laplace smoothing; smaller k (e.g. 0.01)
    generally gives a lower (better) perplexity on held-out text since it
    trusts the training counts more.
    """
    def __init__(self, vocab_size, k=0.01):
        self.vocab_size = vocab_size
        self.k = k
        self.trigram_counts = defaultdict(int)   # (w1, w2, w3) -> count
        self.bigram_counts = defaultdict(int)    # (w1, w2) -> count

    def fit(self, token_ids):
        ids = token_ids.tolist() if torch.is_tensor(token_ids) else list(token_ids)
        for i in range(len(ids) - 2):
            w1, w2, w3 = ids[i], ids[i + 1], ids[i + 2]
            self.trigram_counts[(w1, w2, w3)] += 1
            self.bigram_counts[(w1, w2)] += 1

    def log_prob(self, w1, w2, w3):
        num = self.trigram_counts.get((w1, w2, w3), 0) + self.k
        den = self.bigram_counts.get((w1, w2), 0) + self.k * self.vocab_size
        return math.log(num / den)

    def perplexity(self, token_ids):
        ids = token_ids.tolist() if torch.is_tensor(token_ids) else list(token_ids)
        if len(ids) < 3:
            return float("nan")
        total_log_prob = 0.0
        n = len(ids) - 2
        for i in range(n):
            total_log_prob += self.log_prob(ids[i], ids[i + 1], ids[i + 2])
        avg_neg_log_prob = -total_log_prob / n
        return math.exp(avg_neg_log_prob)


# ---------------------------------------------------------------------------
# LSTM baseline
# ---------------------------------------------------------------------------
class LSTMLanguageModel(nn.Module):
    """
    Standard embedding -> multi-layer LSTM -> dropout -> linear head
    language model. Trained and evaluated with the exact same next-token
    cross-entropy objective as GPTModel, and the same get_batch() random
    chunk sampling, so perplexity numbers are directly comparable.
    """
    def __init__(self, vocab_size, embed_dim=256, hidden_dim=256, num_layers=2, dropout=0.2, tie_weights=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                             batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Linear(hidden_dim, vocab_size)

        if tie_weights:
            assert embed_dim == hidden_dim, "tie_weights requires embed_dim == hidden_dim"
            self.head.weight = self.embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.1)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None, hidden=None):
        x = self.drop(self.embedding(idx))          # (B, T, C)
        out, hidden = self.lstm(x, hidden)           # (B, T, H)
        out = self.drop(out)
        logits = self.head(out)                       # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, greedy=False):
        hidden = None
        # warm up hidden state on the given context
        if idx.shape[1] > 0:
            _, hidden = self.lstm(self.drop(self.embedding(idx)), hidden)

        generated = idx
        cur = idx[:, -1:]
        for _ in range(max_new_tokens):
            x = self.drop(self.embedding(cur))
            out, hidden = self.lstm(x, hidden)
            logits = self.head(out[:, -1, :]) / max(temperature, 1e-8)

            if greedy:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            generated = torch.cat((generated, idx_next), dim=1)
            cur = idx_next
        return generated


if __name__ == "__main__":
    torch.manual_seed(0)

    # --- trigram smoke test ---
    vocab_size = 20
    fake_train = torch.randint(0, vocab_size, (500,))
    fake_test = torch.randint(0, vocab_size, (100,))

    trigram = TrigramLM(vocab_size=vocab_size, k=0.5)
    trigram.fit(fake_train)
    ppl = trigram.perplexity(fake_test)
    print(f"Trigram perplexity on random data: {ppl:.2f}  (should be close to vocab_size={vocab_size} for random data)")
    assert 0 < ppl < 1000
    print("OK: TrigramLM fit + perplexity ran without error.")

    # --- LSTM smoke test ---
    B, T = 4, 16
    model = LSTMLanguageModel(vocab_size=vocab_size, embed_dim=32, hidden_dim=32, num_layers=2, dropout=0.1)
    x = torch.randint(0, vocab_size, (B, T))
    y = torch.randint(0, vocab_size, (B, T))
    logits, loss = model(x, y)
    print("LSTM forward logits shape:", logits.shape, "loss:", loss.item())
    assert logits.shape == (B, T, vocab_size)
    loss.backward()
    print("OK: LSTMLanguageModel forward+backward ran without error.")

    out = model.generate(x[:1, :4], max_new_tokens=5)
    assert out.shape == (1, 9)
    print("OK: LSTMLanguageModel.generate produced the right number of new tokens.")
