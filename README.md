# GPT From Scratch

A decoder-only Transformer language model, built from raw `nn.Linear` / `torch.matmul` / `F.softmax`
primitives up through a full training + evaluation + ablation pipeline — no `nn.MultiheadAttention`,
no `transformers` library. Trained first on character-level Shakespeare, then scaled up to
word-level WikiText-2, and benchmarked against trigram and LSTM baselines.

## Motivation

This started from Andrej Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY)
and was extended into a full small-scale research pipeline: a bigger dataset, a bigger model,
proper epoch-level logging and checkpointing, quantitative evaluation (perplexity, per-token
accuracy), and controlled ablations isolating the effect of depth, attention heads, positional
encoding scheme, dropout, and learning-rate warmup — plus classic (trigram) and neural (LSTM)
baselines to sanity-check that the Transformer is actually earning its complexity.

The goal throughout is **understanding by construction**: every module (attention, feedforward,
residual block, full model, training loop, evaluation, ablation harness) is short enough to read
top to bottom and reason about directly.

---

## Quickstart

```bash
git clone <this-repo-url>
cd gpt-from-scratch
pip install -r requirements.txt
```

**Phase 1/2 — tiny Shakespeare, character-level, single GPU/CPU:**
```bash
python3 tests.py              # unit tests for every module
python3 overfit_test.py       # pipeline sanity check (should converge to loss < 0.1)
python3 train.py              # full training run + sample generation
```

**Phase 3 — WikiText-2, word-level, scaled-up model (needs internet + ideally a GPU):**
```bash
python3 train_wikitext.py --quick                 # fast smoke test, no internet needed
python3 train_wikitext.py                          # full spec run: 6 layers, 8 heads, 512 dim, 1024 ctx
python3 evaluate.py --checkpoint gpt_wikitext2_best.pt
```

By default, `train_wikitext.py`'s full run uses `--min_freq 3 --batch_size 8 --grad_accum_steps 4`
(effective batch size 32, matching the original spec) rather than one giant batch, because raw
WikiText-2's ~76,000-token vocabulary combined with `batch_size=32, block_size=1024` was large
enough to OOM a 16GB T4 in testing — see **GPU Memory Notes** below for the full story and what
to try if you still hit it on your GPU. Add `--use_amp` for fp16 mixed precision if you need more
headroom (correct choice on T4/V100; do not use bf16 on a T4, it lacks native bf16 Tensor Cores).

**Phase 4 — ablations + baselines:**
```bash
python3 ablations.py --quick                        # fast smoke test
python3 ablations.py --epochs 50                     # full spec run (all 5 categories + baselines)
```
Same `--min_freq` / `--batch_size` / `--grad_accum_steps` / `--use_amp` flags apply here.

**Notebooks** (self-contained, upload directly to Kaggle/Colab — no cross-file imports):
- `gpt_from_scratch_kaggle.ipynb` — Phase 1/2
- `gpt_phase3_4_kaggle.ipynb` — Phase 3/4 (set `Internet: On` and `Accelerator: GPU` in notebook settings)

---

## Project layout

| File | Phase | Contents |
|---|---|---|
| `attention.py` | 1 | `MultiHeadAttention` — QKV projection, head splitting, causal mask, output projection. |
| `feedforward.py` | 1 | `FeedForward` — Linear -> ReLU -> Linear, LayerNorm before/after, dropout, 4x inner dim. |
| `block.py` | 1 | `TransformerBlock` — pre-LN attention + residual, then FFN + residual. |
| `gpt_model.py` | 1-4 | `GPTModel` — embeddings, N blocks, final LN, tied-weight head, `generate()`; supports `pos_encoding="learned"` or `"sinusoidal"`. |
| `data_utils.py` | 1/2 | tinyshakespeare download, char-level tokenizer, `get_batch()`. |
| `train.py` | 2 | Training loop: AdamW, warmup+cosine LR, grad clipping, checkpoint, sample generation. |
| `overfit_test.py` | 2 | Single fixed batch, 100 steps, loss must drop below 0.1. |
| `tests.py` | 1/2 | Shape, causal-mask-leakage, gradient-flow, generation-mode, weight-tying tests. |
| `wikitext_data.py` | 3 | WikiText-2 download (HF `datasets` / S3 fallback), word-level tokenizer with `min_freq` thresholding, `WordTokenizer.from_vocab()` for exact checkpoint-vocab reuse, `get_batch()`. |
| `train_wikitext.py` | 3 | Scaled-up training loop: per-epoch logging, perplexity, best-checkpoint saving, early stopping, gradient accumulation (`grad_accum_steps`), optional fp16 mixed precision (`use_amp`). |
| `evaluate.py` | 3 | Test perplexity, per-token accuracy, generation at temperatures 0.5/0.8/1.0/1.2. Reconstructs its tokenizer from the checkpoint's saved vocab rather than re-deriving it, so eval always matches training exactly. |
| `baselines.py` | 4 | `TrigramLM` (count-based, add-k smoothing) and `LSTMLanguageModel`. |
| `ablations.py` | 4 | Runs depth/heads/pos-encoding/dropout/warmup variants + both baselines, logs to `ablation_results.csv`. Shares `min_freq`/`grad_accum_steps`/`use_amp` with `train_wikitext.py`. |
| `gpt_from_scratch_kaggle.ipynb` | 1/2 | Self-contained notebook. |
| `gpt_phase3_4_kaggle.ipynb` | 3/4 | Self-contained notebook. |
| `requirements.txt` | 5 | Pinned dependency versions. |
| `.gitignore` | 5 | Excludes checkpoints, downloaded data, caches. |
| `results/training_curves.png` | 5 | Train/val loss + validation perplexity vs. epoch for the real spec-config run. |
| `results/ablation_results_complete.csv` | 5 | Raw output backing the Metrics section's Ablations table (all 5 categories + both baselines). |

---

## Phase-by-phase notes

### Phase 1 -- Foundation

Built and unit-tested independently, bottom-up:
- **MultiHeadAttention**: single combined QKV projection (`nn.Linear(embed_dim, 3*embed_dim)`)
  split into heads, scaled dot-product attention with a causal (lower-triangular) mask, output
  projection after concatenating heads. Verified with a random-tensor shape test *and* a
  causal-mask leakage test (perturbing the last token must not change any earlier position's
  output -- this catches subtle masking bugs that a shape test alone would miss).
- **FeedForward**: `Linear -> ReLU -> Linear`, LayerNorm on both sides, dropout, 4x inner
  dimension. Because FeedForward is self-normalizing, `TransformerBlock` does not add a second
  LayerNorm before it (see the docstring in `block.py`) -- only one pre-LN before attention.
- **TransformerBlock**: pre-LN attention+residual, then FFN+residual. Verified with an explicit
  backward-pass test checking no NaN/Inf gradients and that the gradient norm is neither
  vanishingly small nor exploding.

### Phase 2 -- Assembly

- **GPTModel**: token + positional embeddings, N `TransformerBlock`s, final LayerNorm, linear
  head with weight tying (`token_embedding.weight is head.weight`) to the token embedding.
- **generate()**: greedy, temperature-scaled sampling, and top-k sampling, all in one method.
- **Training loop**: AdamW, linear warmup + cosine decay learning rate, gradient clipping
  (max norm 1.0), periodic loss estimation on held-out data.
- **Sanity checks**: an overfit-single-batch test (loss must collapse below 0.1 within 100
  steps -- verified in this repo's development run: 4.26 -> 0.018) before trusting any larger
  run, and a full training run on tinyshakespeare.

### Phase 3 -- Scale

- Switched from character-level tinyshakespeare to **word-level WikiText-2**, with a
  frequency-thresholded vocabulary (`min_freq`, default 3) and an `<unk>` token for anything
  below threshold.
- Scaled the model to **6 layers, 8 heads, 512 dim, 1024 context**.
- `train_wikitext.py` logs train loss / val loss / val perplexity every epoch, saves the best
  checkpoint by validation loss, and stops early once validation loss plateaus for a
  configurable number of epochs (default patience = 3). Supports gradient accumulation
  (`grad_accum_steps`) and optional fp16 mixed precision (`use_amp`) to keep the effective batch
  size at spec while fitting in GPU memory -- see **GPU Memory Notes** below.
- `evaluate.py` computes test-set perplexity and per-token accuracy, and generates continuations
  of the same prompt at four temperatures (0.5, 0.8, 1.0, 1.2) so you can see the
  coherence/diversity tradeoff directly. It reconstructs its tokenizer from the checkpoint's
  saved vocab (`WordTokenizer.from_vocab`) rather than re-deriving one from raw text, so
  evaluation is guaranteed to use the exact same token-to-id mapping training did.

### Phase 4 -- Ablations

Each ablation category trains every listed variant **from scratch**, on identical data, for the
same epoch budget, changing exactly one hyperparameter at a time from the shared base config:

| Category | Variants |
|---|---|
| Depth | 2, 4, 6 layers |
| Heads | 4, 8, 16 heads |
| Positional encoding | sinusoidal (fixed, "Attention Is All You Need" Section 3.5) vs. learned (`nn.Embedding`) |
| Dropout | 0.0, 0.1, 0.2 |
| Warmup steps | 0, 100, 1000 |

Plus two baselines for context:
- **Trigram**: count-based `P(w3\|w1,w2)` with add-k smoothing (`k=0.01` default) -- no learned
  parameters at all, pure statistics.
- **LSTM**: an `nn.LSTM`-based language model trained with the identical next-token
  cross-entropy objective and batching scheme as the Transformer, for an apples-to-apples
  perplexity comparison against a pre-Transformer neural architecture.

All results are appended to `ablation_results.csv` (`category, override, val_loss, val_ppl,
params_M, seconds`).

### Phase 5 -- Ship

This section: README, cleanup, requirements, fresh-clone verification, and reproducibility below.

---

## GPU Memory Notes

The full Phase 3 spec (`batch_size=32, block_size=1024`) hit a `CUDA out of memory` error on a
16GB Kaggle T4 during development. Worth documenting because the cause isn't obvious from the
architecture alone:

**Root cause:** raw WikiText-2, tokenized with no frequency threshold (`min_freq=1`), has
roughly **76,000 unique whitespace-split tokens** -- every rare word, number, and typo gets its
own vocab slot. At `batch_size=32, block_size=1024`, the final logits tensor alone
(`(32, 1024, 76000)` floats) is about **9.4 GiB**, before counting attention score matrices,
FFN activations, model parameters, or AdamW's optimizer state. A T4 only has ~14.5 GiB usable
after driver overhead.

**Fixes, in order of impact** (all implemented as parameters, on by default in the full-run path):

1. **`min_freq=3`** -- thresholds rare tokens into `<unk>`, shrinking the vocabulary (and
   therefore the tied embedding table *and* the logits tensor -- the single biggest memory
   consumer) substantially. This is the highest-leverage fix.
2. **`grad_accum_steps=4`** -- `batch_size` is now a *micro*-batch: what's actually held in GPU
   memory during one forward/backward pass. The optimizer only steps after accumulating
   `grad_accum_steps` micro-batches, so the *effective* batch size (`batch_size * grad_accum_steps`,
   default 8 x 4 = 32) still matches the original spec.
3. **`use_amp`** (opt-in) -- fp16 mixed precision via `torch.amp.autocast` + `GradScaler`,
   roughly halving activation memory on top of the above. Deliberately **fp16, not bf16** --
   the T4 is a Turing-generation card without native bf16 Tensor Core support, so bf16 would
   either fail or silently run slow.

**If you still hit OOM** on your specific GPU allocation: lower `batch_size` further (e.g. 4) and
raise `grad_accum_steps` to compensate (e.g. 8, keeping the effective batch at 32), then raise
`min_freq` further (e.g. 5). Also make sure you're not carrying stale tensors across cells in a
notebook -- if you toggle `QUICK_MODE` and rerun, use **Restart & Run All**, not just re-running
later cells; leftover variables from an earlier run stay alive in GPU memory otherwise, which was
part of what caused the original OOM during development.

**A correctness note that came out of this fix:** `evaluate.py` used to rebuild the vocabulary
from scratch at evaluation time, which is a latent bug -- if `min_freq` or the training data ever
differed even slightly between a training run and a later evaluation run, the two would produce
silently different token-to-id mappings, corrupting results without any error being raised.
`evaluate.py` now reconstructs its tokenizer from the checkpoint's saved vocab
(`WordTokenizer.from_vocab(ckpt["vocab"])`) instead, so this can't happen.

---

## Metrics

Real results from a full training + ablation run on WikiText-2 (Kaggle T4). Raw data backing
these tables lives in `results/ablation_results_complete.csv` and `results/training_curves.png`.

### Main model (Phase 3 spec config)

| Metric | Value |
|---|---|
| Layers / Heads / Dim / Context | 6 / 8 / 512 / 1024 |
| Vocab size (`min_freq` used) | ~33,278 (min_freq=3) |
| Parameters | 36.47M |
| Micro-batch / grad_accum_steps / effective batch | 8 / 4 / 32 |
| Mixed precision (fp16) used? | yes |
| Epochs trained | 30 (early stopped, patience=3) |
| Best validation loss | 5.0126 |
| Best validation perplexity | 150.30 |
| Test perplexity | 148.34 |
| Test per-token accuracy | 21.25% |
| Training time | ~51 min (Kaggle T4) |

### Generated samples (prompt: `"The"`)

```
[temperature=0.5]
The <unk> <unk> <unk> <unk> <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , and <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk> , <unk>

[temperature=0.8]
The first time was one of time in January 1942 until 1942 , the following year , and was the following year , for a Robot , and also a member of the <unk> . <eos> = = <unk> = <eos> The following year , the early 1970s , the North

[temperature=1.0]
The named Germain K. tigers . <eos> = = <unk> Nancy claims that illumination = = <eos> Although Hornung had two sons Wuthering Heights the piano , 1893 to worked as a matte dress at a tiara performance as a middle floor , including a publicity techniques . Katie because he

[temperature=1.2]
The room for the Kickstarter Bradley . CCTV holds its current level . Furthermore , Briggs declined , registering a García amphibians , where Barra board of cases used to try and electrolysis . Most countries allow 15 @,@ 150 hotels with incredibly militant association which fell ; 20 deaths ranging
```

### Training curves

![Training & validation loss and validation perplexity for the 6L/8H/512D Transformer on WikiText-2](results/training_curves.png)

Train loss keeps falling through epoch 30, but validation loss bottoms out at epoch 27
(loss 5.0126, perplexity 150.30) and creeps back up afterward -- the classic overfitting
signature, and exactly what the early-stopping logic (`patience=3`) is designed to catch. The
checkpoint saved is from epoch 27, not epoch 30.

<details>
<summary>How this plot was generated</summary>

```python
import matplotlib.pyplot as plt
epochs = [h["epoch"] for h in phase3_result["history"]]
plt.plot(epochs, [h["train_loss"] for h in phase3_result["history"]], label="train")
plt.plot(epochs, [h["val_loss"] for h in phase3_result["history"]], label="val")
plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.savefig("training_curve.png")
```
`phase3_result["history"]` is returned by `train()` in `train_wikitext.py` / the Phase 3/4
notebook's training cell.
</details>

### Ablations

Full results from all 5 categories + both baselines (raw data: `results/ablation_results_complete.csv`):

| Category | Variant | Val Perplexity |
|---|---|---|
| depth | 2 layers | 171.36 |
| depth | 4 layers | 161.08 |
| depth | 6 layers | 150.30 |
| heads | 4 heads | 152.99 |
| heads | 8 heads | 150.30 |
| heads | 16 heads | 153.38 |
| pos_encoding | sinusoidal | 170.04 |
| pos_encoding | learned | 150.30 |
| dropout | 0.0 | 153.14 |
| dropout | 0.1 | 150.30 |
| dropout | 0.2 | 140.14 |
| warmup_steps | 0 | 140.90 |
| warmup_steps | 100 | 150.45 |
| warmup_steps | 1000 | 150.30\* |
| baseline | trigram | 3360.31 |
| baseline | LSTM | 129.04 |

\* Not a separately-logged run -- `warmup_steps=1000` **is** `BASE_CONFIG`, so this value is
identical to (and taken from) the `depth=6` / `heads=8` / `pos_encoding=learned` / `dropout=0.1`
rows above, which are all the same base configuration evaluated once each as the "default" arm
of their respective category.

**Reading the results:** depth and warmup show the clearest effects -- going from 2 to 6 layers
drops perplexity by ~21 points, and removing warmup entirely (140.90) actually *beats* the 1000-step
default (150.30) at this scale, though that's worth treating cautiously rather than as a firm
recommendation (a single 30-epoch run isn't enough evidence to conclude warmup hurts in general;
it may be dataset/scale-specific, or noise). Heads and dropout=0.0 vs. 0.1 barely move the needle.
Dropout 0.2 (140.14) and no-warmup (140.90) are both better than the base config, worth a combined
follow-up run. Both baselines land where you'd expect: the trigram (3360) is far worse than every
Transformer variant, and the LSTM (129.04) is actually the single best perplexity in this table,
beating every Transformer configuration tried -- a useful reality check that a well-tuned
Transformer isn't automatically better than a much simpler recurrent model at this scale
and data size, and a plausible next question for further ablation.

---

## Reproducibility

- All random seeds are fixed (`torch.manual_seed(1337)` in training entry points) -- re-running
  the exact same command with the same PyTorch/CUDA version should reproduce results closely,
  though bit-for-bit determinism across different GPUs/driver versions is not guaranteed (this
  is a general PyTorch/cuDNN limitation, not specific to this code).
- `requirements.txt` pins exact dependency versions used during development.
- Every module has a `__main__` block that runs a fast, self-contained smoke test
  (`python3 <module>.py`), so you can verify your environment is set up correctly before
  committing to a long training run.
- `--quick` flags on `train_wikitext.py` and `ablations.py` run the entire pipeline end-to-end
  on a tiny placeholder corpus in seconds, specifically so you can validate the *mechanics*
  (no crashes, losses decrease, checkpoints save, CSV logs write) before spending GPU time on
  the real thing.
- WikiText-2 download requires general internet access (Hugging Face `datasets` primary path,
  S3 zip mirror fallback). If you're in a network-restricted environment, use
  `local_dir=` / `--local_dir` to point at pre-downloaded `wiki.{train,valid,test}.tokens` files.
- `min_freq`, `grad_accum_steps`, and `use_amp` are recorded in every checkpoint's `config` dict
  (see `train_wikitext.py`), so a saved checkpoint always documents exactly what memory settings
  produced it, independent of what defaults happen to be in the code later.
- `evaluate.py` reconstructs its tokenizer from the checkpoint's saved vocab
  (`WordTokenizer.from_vocab`) rather than re-deriving one from raw text, so evaluation always
  uses the exact same token-to-id mapping the checkpoint was trained with, even if you've since
  changed `min_freq` in your own experiments.

---

## Citations 

(FYI: I didn't read all of them just Attention Is All You Need, rest of them are just certain concepts used throughout the project and for me to comeback and read them later.)

**Core architecture:**
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., &
  Polosukhin, I. (2017). *Attention Is All You Need.* NeurIPS 2017. -- the Transformer
  architecture itself: multi-head scaled dot-product attention, sinusoidal positional encoding,
  the encoder/decoder block structure this repo's decoder-only blocks are adapted from.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models
  are Unsupervised Multitask Learners.* -- GPT-2: decoder-only pretraining, weight tying between
  the input embedding and output projection, pre-LayerNorm block ordering.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.*
  CVPR 2016. -- the residual/skip-connection pattern (`x = x + sublayer(x)`) used in every
  Transformer block here, originally introduced for very deep CNNs.
- Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer Normalization.* -- the normalization
  scheme used throughout `FeedForward` and `TransformerBlock`, chosen over BatchNorm specifically
  because it normalizes per-example rather than across the batch, which matters for
  variable-length sequence models.

**Training procedure:**
- Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* ICLR 2015. --
  the base optimizer.
- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization.* ICLR 2019. --
  AdamW, the optimizer actually used (`torch.optim.AdamW` throughout `train.py`,
  `train_wikitext.py`, `ablations.py`) -- decouples weight decay from the gradient-based update,
  which plain Adam conflates.
- Loshchilov, I., & Hutter, F. (2017). *SGDR: Stochastic Gradient Descent with Warm Restarts.*
  ICLR 2017. -- the cosine learning-rate decay schedule used after warmup in every training loop.
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014).
  *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR 2014. -- the
  regularization technique ablated in Phase 4 (`dropout` category) and used throughout.
- Micikevicius, P., et al. (2018). *Mixed Precision Training.* ICLR 2018. -- the fp16
  autocast + gradient-scaling scheme behind `use_amp` in `train_wikitext.py`/`ablations.py`,
  added specifically to fix the T4 out-of-memory issue documented in **GPU Memory Notes** above.

**Baselines and data:**
- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation. --
  the architecture behind `LSTMLanguageModel` in `baselines.py`, used as the pre-Transformer
  neural baseline in Phase 4.
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer Sentinel Mixture Models.*
  -- introduces the WikiText-2/WikiText-103 datasets used from Phase 3 onward.
- Lhoest, Q., et al. (2021). *Datasets: A Community Library for Natural Language Processing.*
  EMNLP 2021 (System Demonstrations). -- the Hugging Face `datasets` library used as the primary
  WikiText-2 download path in `wikitext_data.py`.

**This project's origin:**
- Karpathy, A. *Let's build GPT: from scratch, in code, spelled out.*
  [YouTube](https://www.youtube.com/watch?v=kCc8FmEb1nY) / [nanoGPT](https://github.com/karpathy/nanoGPT).
  -- Phases 1/2 of this repo follow this video's arc closely, though the implementation is not a
  line-for-line match: it combines Q/K/V into a single projection and splits into heads (matching
  nanoGPT's approach rather than the video's separate per-head modules), adds weight tying,
  gradient clipping, an LR warmup+cosine schedule, and top-k/temperature sampling, none of which
  appear in the video itself.
