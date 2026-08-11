"""
WikiText-2 loading + word-level tokenizer + batch sampler.

WikiText-2's canonical hosts are Hugging Face (`Salesforce/wikitext`) and an
S3 mirror. Both require general internet access that this code assumes is
available in your runtime (e.g. Kaggle with "Internet: On", Colab, or a
local machine) — it is NOT reachable from network-sandboxed dev environments
that whitelist only a handful of domains, so if you're smoke-testing this in
a locked-down sandbox, use `load_wikitext2(..., fallback_tiny=True)` or pass
`local_dir` pointing at files you already have.

Two download strategies are tried in order:
  1. Hugging Face `datasets` library (`pip install datasets`) — the modern,
     maintained, recommended path.
  2. Manual download of the raw wiki.{train,valid,test}.tokens files from
     the S3 mirror used by the original WikiText paper / most LM repos.
"""
import os
import re
import urllib.request
from collections import Counter

import torch

HF_DATASET_NAME = "wikitext"
HF_DATASET_CONFIG = "wikitext-2-raw-v1"

S3_ZIP_URL = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-v1.zip"

SPECIAL_UNK = "<unk>"
SPECIAL_EOS = "<eos>"

# A tiny built-in fallback corpus so every function in this module can be
# smoke-tested even with zero internet access. NOT a substitute for the
# real dataset — only used when explicitly requested.
_TINY_FALLBACK_TEXT = """
= Valkyria Chronicles III =
Senjō no Valkyria 3 is a tactical role playing game developed by Sega .
The game began development in 2010 , carrying over a large portion of the work done on Valkyria Chronicles II .
While it retained the standard features of the series , it also underwent multiple adjustments , such as making the game more forgiving for series newcomers .
= = Gameplay = =
As with previous Valkyria Chronicles games , Valkyria Chronicles III is a tactical role playing game where players take control of a military unit .
Battles are fought in real time on a grid based map , with players taking turns to move their units and attack the enemy .
"""


def _download_wikitext2_via_hf(cache_dir="wikitext2_data"):
    """Primary path: Hugging Face `datasets` library."""
    from datasets import load_dataset  # imported lazily; requires `pip install datasets`

    ds = load_dataset(HF_DATASET_NAME, HF_DATASET_CONFIG, cache_dir=cache_dir)
    texts = {}
    for split, hf_split in [("train", "train"), ("valid", "validation"), ("test", "test")]:
        lines = [row["text"] for row in ds[hf_split] if row["text"].strip() != ""]
        texts[split] = "\n".join(lines)
    return texts


def _download_wikitext2_via_s3(cache_dir="wikitext2_data"):
    """Fallback path: raw zip from the S3 mirror, unzipped manually."""
    import zipfile

    os.makedirs(cache_dir, exist_ok=True)
    zip_path = os.path.join(cache_dir, "wikitext-2-v1.zip")
    if not os.path.exists(zip_path):
        urllib.request.urlretrieve(S3_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(cache_dir)

    base = os.path.join(cache_dir, "wikitext-2")
    texts = {}
    for split, fname in [("train", "wiki.train.tokens"),
                          ("valid", "wiki.valid.tokens"),
                          ("test", "wiki.test.tokens")]:
        with open(os.path.join(base, fname), encoding="utf-8") as f:
            texts[split] = f.read()
    return texts


def load_wikitext2(cache_dir="wikitext2_data", local_dir=None, fallback_tiny=False):
    """
    Returns a dict {"train": str, "valid": str, "test": str}.

    local_dir: if set, expects local_dir/wiki.{train,valid,test}.tokens to
      already exist (useful if you downloaded the dataset separately, or in
      an offline/whitelisted-network environment).
    fallback_tiny: if True and all download strategies fail, use a tiny
      built-in placeholder corpus so the rest of the pipeline is still
      exercisable. Only intended for smoke-testing code, never for real
      training/evaluation numbers.
    """
    if local_dir is not None:
        texts = {}
        for split, fname in [("train", "wiki.train.tokens"),
                              ("valid", "wiki.valid.tokens"),
                              ("test", "wiki.test.tokens")]:
            with open(os.path.join(local_dir, fname), encoding="utf-8") as f:
                texts[split] = f.read()
        return texts

    errors = []
    try:
        return _download_wikitext2_via_hf(cache_dir)
    except Exception as e:
        errors.append(f"huggingface datasets failed: {e}")

    try:
        return _download_wikitext2_via_s3(cache_dir)
    except Exception as e:
        errors.append(f"S3 mirror failed: {e}")

    if fallback_tiny:
        print("WARNING: real WikiText-2 download failed, using tiny built-in "
              "placeholder corpus. Results from this data are NOT meaningful "
              "— re-run with internet access for real numbers.")
        print("Download errors were:\n  " + "\n  ".join(errors))
        return {"train": _TINY_FALLBACK_TEXT, "valid": _TINY_FALLBACK_TEXT, "test": _TINY_FALLBACK_TEXT}

    raise RuntimeError(
        "Could not download WikiText-2 via any strategy. Errors:\n  " + "\n  ".join(errors) +
        "\nIf you're in a network-restricted environment, pass local_dir= pointing "
        "at pre-downloaded wiki.{train,valid,test}.tokens files, or fallback_tiny=True "
        "to smoke-test the pipeline with placeholder text."
    )


_WORD_RE = re.compile(r"\S+")


def simple_word_tokenize(text):
    """
    Whitespace/punctuation-preserving-as-tokens tokenizer. WikiText is
    already pre-tokenized (punctuation is space-separated), so splitting on
    whitespace is the standard, correct approach for this dataset — no need
    for a fancier tokenizer.
    """
    tokens = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        tokens.extend(_WORD_RE.findall(line))
        tokens.append(SPECIAL_EOS)
    return tokens


class WordTokenizer:
    """
    Word-level tokenizer with a frequency-thresholded vocabulary and an
    <unk> token for anything below threshold / unseen at eval time.
    """
    def __init__(self, train_tokens, min_freq=1):
        counts = Counter(train_tokens)
        vocab = [SPECIAL_UNK] + sorted(w for w, c in counts.items() if c >= min_freq and w != SPECIAL_UNK)
        # keep <eos> even if it wasn't already included by the sort (it will be, but be explicit)
        if SPECIAL_EOS not in vocab:
            vocab.append(SPECIAL_EOS)
        self.vocab_size = len(vocab)
        self.stoi = {w: i for i, w in enumerate(vocab)}
        self.itos = {i: w for i, w in enumerate(vocab)}
        self.unk_id = self.stoi[SPECIAL_UNK]

    def encode(self, tokens):
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def decode(self, ids):
        return " ".join(self.itos[i] for i in ids)

    @classmethod
    def from_vocab(cls, stoi):
        """
        Reconstruct a tokenizer from a previously-saved {token: id} mapping
        (e.g. ckpt["vocab"]) instead of re-deriving the vocabulary from raw
        text. This is what evaluate.py should use — rebuilding the vocab
        from scratch at eval time risks a silent mismatch with the
        checkpoint's embedding table if `min_freq` or the training data
        differs even slightly from what was used originally.
        """
        obj = cls.__new__(cls)
        obj.stoi = dict(stoi)
        obj.itos = {i: w for w, i in obj.stoi.items()}
        obj.vocab_size = len(obj.stoi)
        obj.unk_id = obj.stoi[SPECIAL_UNK]
        return obj


def load_and_encode_with_tokenizer(tokenizer, cache_dir="wikitext2_data", local_dir=None, fallback_tiny=False):
    """
    Downloads/loads WikiText-2 and encodes all three splits using an
    *existing* tokenizer (e.g. one reconstructed from a checkpoint via
    WordTokenizer.from_vocab), rather than building a fresh vocabulary.
    Used by evaluate.py so evaluation always matches the exact vocab a
    checkpoint was trained with.
    """
    texts = load_wikitext2(cache_dir=cache_dir, local_dir=local_dir, fallback_tiny=fallback_tiny)
    data = {}
    for split in ("train", "valid", "test"):
        tokens = simple_word_tokenize(texts[split])
        data[split] = torch.tensor(tokenizer.encode(tokens), dtype=torch.long)
    return data


def get_batch(data, block_size, batch_size, device):
    """Same random-chunk sampling scheme used for tinyshakespeare, reused
    here so the transformer/LSTM/trigram training loops share one interface."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def prepare_wikitext2(cache_dir="wikitext2_data", local_dir=None, fallback_tiny=False, min_freq=1):
    """
    End-to-end: download -> tokenize -> build vocab from train -> encode all
    splits. Returns (tokenizer, {"train": LongTensor, "valid": ..., "test": ...}).
    """
    texts = load_wikitext2(cache_dir=cache_dir, local_dir=local_dir, fallback_tiny=fallback_tiny)

    train_tokens = simple_word_tokenize(texts["train"])
    valid_tokens = simple_word_tokenize(texts["valid"])
    test_tokens = simple_word_tokenize(texts["test"])

    tokenizer = WordTokenizer(train_tokens, min_freq=min_freq)

    data = {
        "train": torch.tensor(tokenizer.encode(train_tokens), dtype=torch.long),
        "valid": torch.tensor(tokenizer.encode(valid_tokens), dtype=torch.long),
        "test": torch.tensor(tokenizer.encode(test_tokens), dtype=torch.long),
    }
    return tokenizer, data


if __name__ == "__main__":
    # Smoke test using the built-in tiny fallback corpus (no internet needed).
    tokenizer, data = prepare_wikitext2(fallback_tiny=True)
    print("vocab_size:", tokenizer.vocab_size)
    for split, t in data.items():
        print(f"{split}: {len(t)} tokens")

    x, y = get_batch(data["train"], block_size=8, batch_size=4, device="cpu")
    print("batch x shape:", x.shape, "y shape:", y.shape)
    assert x.shape == y.shape == (4, 8)
    print("OK: get_batch shapes correct.")
