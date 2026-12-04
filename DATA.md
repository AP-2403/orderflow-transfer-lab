# Data

## Why crypto is the primary domain

TradeFM's dataset is proprietary and its result is therefore unreproducible by anyone outside J.P. Morgan. That is itself part of the motivation here. Crypto exchange data solves this and happens to be a *better* testbed for the specific question:

- **Free, bulk, tick-level, no license.** Full historical trade and order-book-diff archives are published as downloadable ZIPs.
- **Thousands of assets** across liquidity tiers — matches the "breadth" premise of the recipe.
- **Multiple independent venues** (Binance, OKX, Bybit, Kraken, Coinbase) trading *the same underlying assets* under different matching rules, fee structures, tick sizes, and participant mixes. This is a cleaner analogue of TradeFM's geographic transfer test than geography is, because the *asset* is held constant while the *market structure* varies. Cross-geography transfer confounds asset composition with market structure; cross-venue transfer does not.
- **24/7**, so no session-open/close discontinuities to special-case in the `Δp_t` feature (note: this means the "relative to day's open" feature needs a defined UTC daily anchor — document the choice).

The equities replication (LOBSTER) is a robustness check, not the primary result.

---

## Primary sources

### Binance public data archive (source venue S)
`https://data.binance.vision/`

Bulk daily/monthly ZIPs, no API key, no rate limit. Directory pattern:
```
data/spot/daily/trades/{SYMBOL}/{SYMBOL}-trades-{YYYY-MM-DD}.zip
data/spot/daily/aggTrades/{SYMBOL}/...
data/futures/um/daily/trades/{SYMBOL}/...
data/futures/um/daily/bookTicker/{SYMBOL}/...
```
`trades` gives per-execution records (price, qty, timestamp ms, isBuyerMaker). `bookTicker` gives best-bid/ask updates. Checksums published alongside each file.

**Important limitation to design around:** the free spot archive gives *executions* and best-quote updates, not full Level-3 add/cancel messages. This actually matches TradeFM's own premise — it explicitly trains on a **partially observed** event stream rather than the full LOB (§1, contribution 2). Our `a_t ∈ {add, cancel}` must therefore be derived, not observed. Two options, decide in Week 2 and log the choice:
- **(i) Reconstruct** add/cancel from L2 depth-diff streams (`@depth` archives) — closer to true Level-3, more preprocessing work.
- **(ii) Redefine the action feature** for the executions-only setting (e.g. aggressor side / maker-taker flag, which `isBuyerMaker` gives directly). Simpler, honest, and requires a clear statement in the paper that our event alphabet differs from TradeFM's.

Recommendation: start with (ii) to get the pipeline end-to-end, then add (i) if time permits. The transfer decomposition (Study A) does not depend on which alphabet is used, as long as it is identical across venues.

### OKX (target venue T, primary)
`https://www.okx.com/priapi/v5/broker/public/orderRecord` → historical data page publishes daily trade archives.
Public data dumps: `https://static.okx.com/cdn/okex/traderecords/trades/daily/`

### Kraken (target venue T, secondary)
`https://support.kraken.com/hc/en-us/articles/360047124832` → free quarterly OHLCVT and trade history downloads.

### Bybit (optional third venue)
`https://public.bybit.com/trading/` → daily per-symbol trade CSVs.

### LOBSTER (equities robustness check)
`https://lobsterdata.com/info/DataSamples.php` — free full-day sample (2012-06-21) for AMZN, AAPL, GOOG, INTC, MSFT at levels 1/5/10/30. Genuine Level-3 message data with explicit submit/cancel/execute event types. Small, but it is real equity Level-3 and lets us state the equities result is not vacuous.

Optional if more equities data is needed: Nasdaq publishes sample ITCH 5.0 files via its FTP/emi portal.

---

## Universe selection (frozen before Week 4)

60 symbols, chosen once and never revisited:
- 20 high-liquidity, 20 medium, 20 low, tiered by 30-day notional volume on the **source** venue over a fixed lookback window predating the training period.
- Must be listed on **all** venues used, so cross-venue transfer holds the asset constant.
- Frozen list written to `configs/universe.yaml` with the selection date and the lookback window. Any later drop requires a logged reason in `PRE-REGISTRATION.md`.

---

## Splits

Strictly chronological, with an embargo gap to prevent leakage through the EW-VWAP state and the rolling context window:

```
tokenizer calibration : first 30 days of source-venue train period   (frozen bin edges)
train                 : months 1–6
[embargo: 5 days]
validation            : month 7            (decoding-config selection, early stopping)
[embargo: 5 days]
test                  : months 8–9         (all reported numbers)
```

Target-venue data uses the **identical calendar dates** so venue effects are not confounded with time. This is essential and is a design advantage over TradeFM, whose US train period (Feb 2024–Dec 2024) and APAC eval period (Jan 2025) do not overlap.

Embargo rationale: the EW-VWAP estimator and the 1024-event context both carry state across the split boundary. Without a gap, the first sequences of the validation set are partially conditioned on training data.

---

## Preprocessing pipeline (`src/data/`)

1. `download.py` — fetch ZIPs, verify checksums, cache to `data/raw/{venue}/{symbol}/`. Idempotent, resumable.
2. `normalize.py` — unify heterogeneous venue schemas into one canonical event schema. **This is where most of the bugs will be**; write schema-validation assertions per venue.
3. `midprice.py` — EW-VWAP with time-based halflife per liquidity tier.
4. `features.py` — build Δt, log-volume, normalized depth, relative price level.
5. `tokenize.py` — fit/apply bin edges; emit composite tokens *and* the per-feature bin indices (both are needed: composite for B-flat, per-feature for B-fact/soft/wass).
6. `sequence.py` — chunk into 1024-event sequences per date-asset pair; emit length metadata (required for the per-position and length-matched analyses).

**Store per-sequence length metadata from the start.** The length confound is one of the paper's three findings; discovering at Week 8 that lengths were not recorded would be expensive.

---

## Sanity checks before any modeling (Week 2 gate)

Do not proceed to training until all of these pass:

- [ ] Feature distributions qualitatively match the published Figure 1: Δt roughly exponential, volume power-law, depth leptokurtic/Laplace-like.
- [ ] Token distribution is roughly uniform-ish across bins (the stated purpose of the hybrid quantile/equal-width scheme). Large empty-bin mass means the binning is misapplied.
- [ ] Outlier bins hold ≈1% mass per tail where they should.
- [ ] Cross-venue representation premise. **Re-specified 2026-08-14 — the original wording was vacuous and could not have failed.** It asked for "similar scale-invariant but different raw-unit distributions" across venues for the same asset. For an arbitraged asset the venue mid-price ratio is ~0.99908, so normalizing by the mid divides both samples by nearly the same constant, and KS is invariant to that — the raw-vs-normalized half was untestable by construction. The correct comparator is **cross-asset, not cross-venue**: same-asset-across-venues KS should be far below the cross-asset baseline. Measured: **0.046 vs 0.212, i.e. 4.7× closer**, so venue is second-order against asset identity — which is what the pooling premise actually requires. Keep the vacuity documented as a companion line rather than deleting it; it is a real limitation of testing scale-invariance on an arbitraged asset.
- [ ] Sequence-length distributions per venue recorded and plotted. Expect them to differ; that difference is data for H3.
