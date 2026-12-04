"""Stage 3 — EW-VWAP mid-price estimator (METHODS.md §1; TradeFM §A.3 Eq. 3).

    N_t = a*(p_t*v_t) + (1-a)*N_{t-1}
    D_t = a*v_t       + (1-a)*D_{t-1}
    mid_t = N_t / D_t
    a = 1 - exp(-ln2 * dt / halflife)          # TIME-based, per-event dt

Two choices worth stating because they change every downstream price feature:

*   The estimate attached to event t is the PRE-UPDATE estimate mid_{t-1}
    (`midprice.causal_pre_update`). Normalising an event's own price by an
    estimator that has already absorbed that price shrinks depth toward zero
    mechanically. The first event of a day has no prior, so it uses its own price
    and consequently has depth exactly 0.

*   Halflife is a property of the ASSET's liquidity tier, assigned once from the
    source venue, and applied identically on both venues. A venue-dependent
    halflife would make the normalised features differ across venues for reasons
    that have nothing to do with market structure.

The recurrence is a first-order linear scan with time-varying coefficients. It is
implemented as an explicit loop rather than a vectorised cumprod: the cumprod form
underflows whenever dt >> halflife (a is then ~1 and 1-a ~ 1e-16), and this
estimator is load-bearing enough that an obviously-correct implementation is worth
more than the speed. `_ew_vwap_reference` exists so the tests can pin the
semantics independently.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

from .common import (assets, calibration_range, date_range, load_config,
                     path, save_config, tier_of)

LN2 = math.log(2.0)


def ew_vwap(dt_s: np.ndarray, price: np.ndarray, qty: np.ndarray,
            halflife_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (mid_post, mid_pre).

    mid_post[t] is the estimate after folding in event t.
    mid_pre[t]  is the estimate before event t (mid_post[t-1]); mid_pre[0] = price[0].
    """
    n = len(price)
    if n == 0:
        return np.empty(0), np.empty(0)

    d = dt_s.tolist()
    p = price.tolist()
    q = qty.tolist()
    post = [0.0] * n
    pre = [0.0] * n

    N = p[0] * q[0]
    D = q[0]
    post[0] = p[0]
    pre[0] = p[0]
    k = -LN2 / halflife_s

    for t in range(1, n):
        pre[t] = N / D
        a = 1.0 - math.exp(k * d[t])
        b = 1.0 - a
        N = a * (p[t] * q[t]) + b * N
        D = a * q[t] + b * D
        post[t] = N / D

    return np.asarray(post), np.asarray(pre)


def _ew_vwap_reference(dt_s, price, qty, halflife_s):
    """Deliberately naive transcription of the equations, for tests only."""
    N = D = None
    post, pre = [], []
    for t in range(len(price)):
        if t == 0:
            N, D = price[0] * qty[0], qty[0]
            pre.append(price[0])
            post.append(N / D)
            continue
        pre.append(N / D)
        a = 1.0 - math.exp(-LN2 * dt_s[t] / halflife_s)
        N = a * (price[t] * qty[t]) + (1.0 - a) * N
        D = a * qty[t] + (1.0 - a) * D
        post.append(N / D)
    return np.asarray(post), np.asarray(pre)


# --------------------------------------------------------------- halflife calibration
def calibrate_halflives(cfg: dict) -> dict:
    """Resolve the per-tier halflife using the rule fixed in the config.

        halflife_tier = 2 s x (median dt of tier / median dt of high tier)

    Measured once, on the SOURCE venue only, over the calibration window, then
    frozen into the config. This is a free parameter and the point of computing it
    from a pre-declared rule is that it is not tuned against any outcome.
    """
    src = cfg["source_venue"]
    tiers = tier_of(cfg)
    per_tier: dict[str, list] = {}
    for asset in assets(cfg):
        vals = []
        for day in calibration_range(cfg):
            f = path(cfg, "processed", "normalized", src, asset, f"{day.isoformat()}.parquet")
            if not f.exists():
                continue
            ts = pd.read_parquet(f, columns=["ts_ms"])["ts_ms"].to_numpy()
            if len(ts) > 1:
                vals.append(np.diff(ts) / 1000.0)
        if vals:
            per_tier.setdefault(tiers[asset], []).append(np.concatenate(vals))

    med = {t: float(np.median(np.concatenate(v))) for t, v in per_tier.items()}
    if "high" not in med:
        raise RuntimeError("no high-tier data; cannot anchor halflife rule")
    base = float(cfg["midprice"]["halflife_seconds"]["high"])  # 2.0 s, from METHODS.md
    ratios = {t: med[t] / med["high"] for t in med}
    applied = {t: (base if t == "high" else round(base * ratios[t], 1)) for t in med}

    cfg["midprice"]["halflife_seconds"] = {t: float(applied[t]) for t in ["high", "medium", "low"]
                                           if t in applied}
    cfg["midprice"]["measured_median_dt_seconds"] = {t: round(v, 5) for t, v in med.items()}
    cfg["midprice"]["measured_ratio_vs_high"] = {t: round(v, 3) for t, v in ratios.items()}
    save_config(cfg)
    print("[midprice] halflife calibration (source venue, calibration window):")
    for t in ["high", "medium", "low"]:
        if t in med:
            print(f"    {t:7} median dt={med[t]:.4f}s  ratio={ratios[t]:.2f}x  "
                  f"-> halflife={applied[t]}s")
    return cfg


# --------------------------------------------------------------- stage runner
def run(cfg: dict) -> None:
    tiers = tier_of(cfg)
    hl = cfg["midprice"]["halflife_seconds"]
    if hl.get("medium") is None or hl.get("low") is None:
        raise RuntimeError("halflives not calibrated; run `midprice --calibrate` first")
    floor = float(cfg["event"]["dt_floor_seconds"])
    recs = []

    for vname in (cfg["source_venue"], cfg["target_venue"]):
        for asset in assets(cfg):
            h = float(hl[tiers[asset]])
            out_dir = path(cfg, "processed", "midprice", vname, asset)
            out_dir.mkdir(parents=True, exist_ok=True)
            for day in date_range(cfg):
                src = path(cfg, "processed", "normalized", vname, asset,
                           f"{day.isoformat()}.parquet")
                out = out_dir / f"{day.isoformat()}.parquet"
                if out.exists() or not src.exists():
                    continue
                df = pd.read_parquet(src)
                ts = df["ts_ms"].to_numpy()
                dts = np.empty(len(ts))
                dts[0] = 0.0
                dts[1:] = np.maximum(np.diff(ts) / 1000.0, floor)
                post, pre = ew_vwap(dts, df["price"].to_numpy(), df["qty"].to_numpy(), h)
                pd.DataFrame({"ts_ms": ts, "mid_pre": pre, "mid_post": post,
                              "dt_s": dts}).to_parquet(out, index=False, compression="zstd")
                recs.append({"venue": vname, "asset": asset, "date": day.isoformat(),
                             "halflife_s": h, "events": int(len(df))})
            print(f"[midprice] {vname}/{asset} halflife={h}s", flush=True)

    path(cfg, "processed", "manifest_midprice.json").write_text(json.dumps(recs, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    ap.add_argument("--calibrate", action="store_true",
                    help="measure and freeze per-tier halflives, then exit")
    a = ap.parse_args()
    c = load_config(a.config)
    if a.calibrate:
        calibrate_halflives(c)
    else:
        run(c)
