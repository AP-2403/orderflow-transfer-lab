# Methods Specification

Implementable detail for every component. Where a choice mirrors TradeFM, that is deliberate — the point is to audit *that* recipe, so the baseline must be a faithful reimplementation at small scale.

---

## 1. Event representation

An event is `e_t = (Δt_t, δp_t, v_t, a_t, s_t)` plus contextual features.

**Core features (scale-invariant, following the published recipe):**

| Feature | Definition | Notes |
|---|---|---|
| `Δt_t` | wall-clock seconds since previous event | heavy-tailed; **over-dispersed relative to exponential in our data** — see note below |
| `v_t` | `log(1 + V_t)` where `V_t` is **quote notional**, not base units | **deliberate divergence from the published recipe — see note below** |
| `δp_t` (depth) | `(p_order − p̂_mid) / p̂_mid` | unitless ratio, reported in bps |
| `Δp_t` (level) | `(p̂_mid − p_0) / p_0` | vs. session open; contextual, not predicted |
| `a_t` | action ∈ {add, cancel} | categorical |
| `s_t` | side ∈ {bid, ask} | categorical |

> **Divergence 1 — size measure (resolved 2026-08-14, forced by gate G2).** TradeFM's `V_t` is raw **share volume**, and its `log(1+V)` transform is presented as making size scale-invariant. In crypto base units it is not: median trade size spans **255,474×** across our six dev assets (BTC 0.00137, ZRX 350), and the log transform compresses dynamic range without *centering*, so BTC placed 98.8% of its events in v-bin 0 while ZRX placed 0.0% there. Two assets occupied nearly disjoint regions of a supposedly shared vocabulary: the feature was encoding *which asset* rather than *how big*. Under **quote notional** (USD value) the cross-asset span is ~3×. We use quote notional; `event.size_measure` retains `base_units` so the finding is reversible and reproducible.
>
> This is not a bug in TradeFM. US equity share counts are broadly comparable across stocks, so the feature *is* scale-invariant in its home domain. That is precisely the point: **one of the four "scale-invariant" features owes its invariance to a property of US equities rather than to the construction itself.** It is direct evidence for the C1/C2 split in `BRIEF.md` §1, obtained before any model was trained, and it belongs in the paper as a result — alongside the honest statement that our baseline therefore diverges from the published recipe on this axis.

> **Divergence 2 — order-event definition.** Executions-only with 1 ms same-side aggregation, resolved 2026-08-14 (see `STATUS.md`). Our event alphabet is not TradeFM's add/cancel alphabet. Study A is unaffected as long as the alphabet is identical across venues, which it is, but the divergence must be stated in the paper rather than left for a reader to infer.

> **Shape note — Fig. 1 claims do not fully transfer.** TradeFM's Figure 1 characterizes price features as Laplace, volume as power-law, and interarrival time as exponential. In our data only the first holds cleanly. Trade size bends away from a clean power law, and interarrival times are **clearly over-dispersed** — CV 1.9–2.2 across tiers against exactly 1 for an exponential. Over-dispersion of this kind is the signature of clustered/self-exciting arrivals, which is well established for order flow and which TradeFM itself invokes when motivating Hawkes baselines; the exponential in their Fig. 1 is a simplification even in equities. Report ours in coordinates where the claimed shape is a straight line, so the deviation is visible rather than buried.

**Mid-price estimator.** Reimplement EW-VWAP exactly as specified (TradeFM §A.3, Eq. 3): two EMAs, one on `p_exec · v` and one on `v`, ratio taken, smoothing factor `α` from a **time-based** halflife (not event-count-based — this is the whole point of the estimator).

```
N_t = α·(p_exec_t · v_t) + (1−α)·N_{t−1}
D_t = α·v_t            + (1−α)·D_{t−1}
p̂_mid_t = N_t / D_t
α = 1 − exp(−ln2 · Δt / halflife)     # time-based, per-event Δt
```
Halflife: 2 seconds for high-liquidity, scaled by liquidity tier. **Log the halflife choice per tier in the config** — it is a free parameter that affects every downstream normalized feature and must not be silently tuned.

**Contextual (conditioning, not predicted):** liquidity bin `i_l` (3 tiers), price-level bin `i_Δp` (32 bins), and — replacing TradeFM's market/participant indicator, which requires proprietary participant labels we do not have — a **venue indicator** `i_venue`. This substitution is a deliberate design change and must be stated in the paper: our conditioning axis is venue, not observation level.

---

## 2. Tokenizer

### 2.1 Baseline (faithful reimplementation)

Binning, per the published spec:
- Price-related features (`δp`, `Δp`): **equal-frequency (quantile)** binning.
- Log-transformed features (`v`, `Δt`): **equal-width** binning on the log values.
- Outliers: exclude above the 99th percentile for every feature; additionally below the 1st percentile for `δp` and `Δp`. Reserve dedicated bins for out-of-range values.
- Bin counts: `n_δp = 16`, `n_v = 16`, `n_Δt = 16`, `n_s = 2`, `n_a = 2` → composite vocab **16,384**.
- Calibrate on a fixed first-30-days window of the source venue. Frozen thereafter.

Composite token (mixed radix):
```
i_trade = i_a·(n_s·n_δp·n_v·n_Δt)
        + i_s·(n_δp·n_v·n_Δt)
        + i_δp·(n_v·n_Δt)
        + i_v·(n_Δt)
        + i_Δt
```

Model input tuple: `[i_l, i_venue, i_Δp, i_trade]`.

### 2.2 Recalibration (Study A)

"Target-recalibrated tokenizer" = **refit bin edges on target-venue data using the identical procedure and the identical bin counts**, then re-tokenize T. Bin *indices* keep their meaning ordinally (bin 3 is still the 3rd quantile) but map to different numeric ranges. This is the market analogue of swapping a vocabulary between languages while keeping the model body.

Important: A1 (recalibrated tokenizer, frozen weights) is only meaningful because bin indices are ordinally aligned across calibrations. Document this assumption explicitly — it is the load-bearing assumption of the whole decomposition, and a reviewer will poke it.

### 2.3 Ordinal variants (Study B)

Four head/loss configurations, matched params (±3%) and identical token budget:

| ID | Head | Loss |
|---|---|---|
| **B-flat** | single softmax over 16,384 | flat cross-entropy (baseline = published recipe) |
| **B-fact** | 5 factorized heads, autoregressive within-event in order (a, s, δp, v, Δt) | flat CE per head, summed |
| **B-soft** | factorized | soft-label / label-smoothed-over-neighbors CE on ordinal features (Diaz & Marathe style) |
| **B-wass** | factorized | Wasserstein-over-bins loss on ordinal features (Frogner et al. style), CE on categoricals |

Within-event autoregression order is **locked** to (a, s, δp, v, Δt) — coarse-categorical first, then price, then size, then time. Chosen a priori for causal plausibility of the message construction; not tuned.

Parameter matching: the flat head has `d_model × 16384` output params. Factorized heads have `d_model × (2+2+16+16+16)`. Rebalance by widening `d_model` or adding a layer in the factorized variants until params match within 3%. **Log the exact param counts in the results table** — this is the first thing a reviewer checks.

---

## 3. Model

Decoder-only Transformer, Llama-style: RMSNorm, SwiGLU MLP, RoPE, grouped-query attention. Trained from scratch.

**Frozen budget: 60.55M params.** *(Corrected 2026-08-14 — the earlier "~40M" was an arithmetic error: it counted a 2-matrix FFN where SwiGLU has three, and omitted embeddings and the output head. The architecture below is unchanged and correct; only the stated figure was wrong. See `PRE-REGISTRATION.md` addendum.)*
- context length: 1024 events
- hidden layers: 12
- embedding dim: 512
- intermediate MLP: 2048 (1:4 ratio)
- attention heads: 8
- KV heads (GQA): 2
- optimizer: AdamW, lr 3e-4, cosine schedule, 500 warmup steps
- precision: bf16
- epochs: 1 pass over unique tokens for main results; a repeated-data ablation (4 epochs, matching the published schedule) reported separately

Tabular input embedding: each of `[i_l, i_venue, i_Δp, i_trade]` gets its own embedding table; concatenate; linear-project to `d_model`.

**Trainable parameter sets per adaptation condition (locked):**

| Cond. | Tokenizer | Embedding tables | Transformer body | Output head |
|---|---|---|---|---|
| A0 | source | frozen | frozen | frozen |
| A1 | target-recal | frozen | frozen | frozen |
| A2 | target-recal | **trainable** | frozen | **trainable** |
| A3 | target-recal | trainable | trainable | trainable |
| A4 | target-recal | trainable (from scratch) | trainable (from scratch) | trainable (from scratch) |

A2 and A3 use the same optimization budget. A4 uses the same *total* compute as A3 for a fair "was pretraining worth anything" comparison — state the budget explicitly.

---

## 4. Controls

- **C1 unigram_S→T**: empirical token distribution fitted on S, evaluated as a 0th-order LM on T.
- **C2 unigram_T**: fitted on T. Oracle marginals; gives the entropy floor for marginal-only explanation.
- **C3 shuffled-T**: S-model evaluated on T sequences with event order randomly permuted within each date-asset sequence. Preserves marginals exactly, destroys all temporal dependence. The gap between C3 and A0 is the model's usable conditional signal on T.
- **C4 trigram_S→T**: backoff trigram over the composite token, fitted on S. Cheap conditional baseline.

C3 is the sharpest control in the paper. If `NLL(A0) ≈ NLL(C3)`, the model contributes nothing conditional on the target venue, regardless of how good the perplexity looks.

---

## 5. Evaluation

### 5.1 Likelihood-side

- **nats per event**, aggregate and **per feature**. Per-feature decomposition is only available for factorized heads — this is a stated reason B is folded into A.
- **Entropy-normalized NLL:** report `NLL(model) − NLL(C2_oracle_unigram)` so numbers are comparable across recalibrated tokenizers. Never report a bare cross-tokenizer perplexity comparison as a headline (this is the Cotterell et al. 2018 point).
- **Per-position curves:** NLL bucketed into deciles of position within sequence, plotted per venue. Directly addresses the length confound.
- **Length-matched venue comparison:** truncate/subsample all venues to a common sequence-length distribution and re-report. This is the corrected version of the published Figure 5.

### 5.2 Generation-side

- KS statistic and W1 against real held-out marginals for Δt, volume, price depth. Mean-variance normalize before W1 (LOB-Bench convention).
- **Tail-specific W1**: computed on the top 1% of the volume and Δt distributions separately from the IQR. This is the metric H5 is registered against.
- **Run-length structure**: distribution of lengths of runs of consecutive identical composite tokens, real vs. generated. The metric H4 is registered against; also the direct evidence that repetition penalties damage order flow.
- Stylized facts (return ACF, |return| ACF, kurtosis vs. Δt_r) — secondary sanity check.

### 5.3 Decoding sweep (Study B)

Grid, all at 5 seeds:
- temperature ∈ {0.7, 0.8, 0.9, 1.0, 1.1}
- top-k ∈ {off, 50, 200}
- top-p ∈ {0.9, 0.95, 1.0}
- repetition penalty ∈ {1.0, 1.05, 1.2}

**Calibrated decoding** = select the configuration minimizing summed normalized W1 across marginals on a *validation* split, then report on test. Compare against (i) the published default (multinomial + rep penalty 1.2) and (ii) pure ancestral sampling (T=1.0, no truncation, no penalty).

Note: generation for the marginal/tail/run-length metrics does **not** require a market simulator — these are order-flow-level statistics computable directly from generated token sequences. A simulator is only needed for the secondary stylized-facts check. If a simulator is used, use **ABIDES** rather than building one; do not spend weeks on a bespoke matching engine.

---

## 6. Reproducibility requirements

- One YAML in `configs/` per run, named identically to its output directory under `results/`.
- Every figure/table regenerable by a single script in `src/` given the config.
- Seeds logged; exact package versions pinned in `requirements.txt`.
- Data download and preprocessing scripted end to end (`src/data/`), no manual steps.
