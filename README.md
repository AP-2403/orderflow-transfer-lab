# Order-Flow FM Transfer

A learning project: building a small generative model of market order flow from scratch, end to end, to understand how "foundation models" for market microstructure are put together and evaluated.

The project is organised around one question from recent work on such models (notably the TradeFM paper, Kawawa-Beaudan et al., 2026):

> When a model trained on one exchange is evaluated on another exchange, how much of what carries over is learned market behaviour, and how much comes from the way the data was preprocessed and tokenized?

The setup uses free public trade data from two crypto exchanges trading the same assets: **Binance** (where the model is trained) and **OKX** (where transfer is tested).

---

## What's built so far

### 1. Data pipeline: raw trades → tokens (`src/data/`)

| Stage | What it does |
|---|---|
| Download | Fetches daily trade archives from both exchanges' public data sites; verifies Binance's SHA-256 checksums (OKX publishes none, so files are checked for readability instead) |
| Normalize | Converts both exchanges' formats into one event schema. Fills on the same side within 1 ms are merged into a single order event |
| Mid-price | Estimates a reference mid-price as an exponentially weighted VWAP, with a different half-life for high / medium / low liquidity assets |
| Features | Turns each event into scale-free features: time since previous event, trade size (quote currency, log scale), price distance from mid, mid relative to the day's UTC-midnight anchor, single fill vs. sweep, buy vs. sell |
| Tokenize | Bins each feature (16 × 16 × 16 × 2 × 2) into one of **16,384** composite tokens. Bin edges are fit on the first 30 days of Binance data only |
| Recalibrate | Builds a second tokenization of OKX with bin edges refit on OKX, so the two can be compared |
| Sequence / pack | Cuts the stream into 1,024-event sequences and splits train / validation / test by date, with 5-day gaps between splits so no sequence leaks across them |

**Scale of the full run:** 60 symbols (20 each from high, medium and low liquidity tiers, listed on both exchanges), 1 Jan – 30 Sep 2025. That is 64 GB of raw archives, holding 7.0 billion raw fills, which become **1.73 billion order events** in **1.7 million sequences**.

**Sanity checks:** before scaling up, the pipeline was tested on a 30-day, 6-asset development slice against 11 checks: heavy tails where expected, bin occupancy, vocabulary coverage, and same-asset-across-exchanges vs. different-asset distributions. All 11 passed.

![Feature distributions by liquidity tier](results/figures/fig_feature_dists.png)

*Engineered features on Binance, January 2025, split by liquidity tier. Price depth is sharply peaked with fat tails, and narrower for more liquid assets. Trade sizes have power-law tails (α ≈ 1.46). One result differs from what the TradeFM paper reports: time between events is not exponential. Every tier has more long gaps than an exponential distribution predicts (coefficient of variation 1.9–2.2, against 1 for an exponential).*

![Cross-exchange checks](results/figures/fig_gate_diagnostics.png)

*(A) BTC's price-depth distribution is almost identical on Binance and OKX, which is what makes testing transfer between them meaningful. (B) OKX has about 3× fewer events per asset per day (median 31.8k vs. 94.0k). (C) Share of events in the reserved out-of-range bins: higher on OKX for time gaps and price depth, because the bins were fit on Binance.*

### 2. Model (`src/model/`)

A Llama-style decoder-only transformer written from scratch:
- RMSNorm, SwiGLU feed-forward, rotary position embeddings (RoPE), grouped-query attention
- An input embedding that combines the trade token with context (liquidity tier, venue, price level)
- **Full size:** 60.55M parameters (12 layers, width 512, 8 query heads / 2 key-value heads, context 1,024)
- **Development size:** 11.2M parameters, small enough to train on a laptop CPU

The parameters are split into a "body" (the transformer layers and their norms) and an "interface" (the input embeddings and output layer). Transfer experiments can then freeze one part and retrain the other.

### 3. Training (`src/train/`)

- Trainer over packed sequences: AdamW, warmup and cosine schedule
- Checkpoints save weights, optimizer state and random-number state, so an interrupted run resumes exactly. Checked: a resumed run matched an uninterrupted one bit for bit
- Adaptation runner for the transfer conditions: evaluate as-is, retrain only the interface, fine-tune everything, or train from scratch on the target

### 4. Evaluation (`src/eval/`)

- **NLL (negative log-likelihood) per event**, overall and by position in the sequence (does the model use long context, or only the last few events?)
- **Entropy-normalized NLL:** NLL minus the entropy of the split's own token frequencies. This makes numbers comparable across different tokenizations
- **Baselines:** uniform guessing, unigram (token frequencies), interpolated trigram, and the model scored on shuffled sequences
- KS and Wasserstein-1 distances for comparing distributions of generated and real data (implemented)

## First result: the baseline model learns real structure

The 11.2M development model was trained for one full pass over the development slice (Binance, 6 assets, 30 days, 37.6M training events; about 12.7 hours on CPU). On the held-out Binance test split (2.5M events):

| Predictor | NLL (nats / event) | Perplexity |
|---|---|---|
| Uniform over 16,384 tokens | 9.70 | 16,384 |
| Unigram (token frequencies) | 8.97 | 7,878 |
| Trigram (last two events) | 6.65 | 769 |
| **Transformer** | **5.97** | **392** |
| Transformer, events shuffled within each sequence | 10.16 | 25,822 |

- The model beats the trigram baseline by 0.67 nats per event, roughly halving perplexity, so it captures structure beyond short-range patterns.
- On shuffled sequences it does *worse than uniform guessing*. Its predictions depend on the order of events, not just on how often each token appears.
- Per-position NLL backs this up. The trigram's NLL is flat across positions in the sequence. The model's falls by about 0.29 nats from the first few events to positions past ~128 events, so it uses long context.

![Baseline learning curve](results/figures/fig_learning_curve.png)

*Validation NLL during training. It drops below the trigram baseline after about 800 steps (~6.5M events) and ends the epoch at 5.73. Baseline lines here are measured on the validation split, so they differ slightly from the test numbers in the table.*

A small end-to-end run of the full transfer setup (3 symbols, 2 seeds, very short training) has also been done to check the plumbing. Its numbers are near uniform by design and are not results.

## Running on a GPU

`gpu_run/` holds a notebook (`RUN_WEEK5.ipynb`) and driver (`week5.py`) for training the full-size model on Kaggle or Colab. Free notebooks cap session length, so the work is split into resumable units. Before training, the notebook checks the environment, verifies data checksums, runs the correctness tests, and measures throughput.

## Repository layout

```
src/
  data/      download, normalize, midprice, features, tokenize, recalibrate, sequence, gate
  model/     transformer
  train/     train, adapt, pack, pilot
  eval/      nll, controls (baselines), harness, position
  figures/   plotting scripts
configs/     data, universe (the 60 symbols) and training configs
tests/       correctness tests for the data pipeline and model
gpu_run/     cloud-GPU notebook and driver
results/     figures, data-check outputs, run summaries (JSON)
METHODS.md   model, tokenizer and metric specification
DATA.md      data sources and preprocessing spec
```

## Running it

Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# correctness tests (66 checks: causality, RoPE, parameter freezing,
# baseline normalisation, tokenizer round-trips, ...)
python -m tests.test_model
python -m tests.test_data_pipeline

# full data pipeline (downloads ~64 GB; see DATA.md)
./run_full_pipeline.sh
```

Data, model checkpoints and reference PDFs are not included. All data is rebuildable from the exchanges' public archives with the scripts in `src/data/`.
