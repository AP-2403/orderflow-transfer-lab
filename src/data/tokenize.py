"""Stage 5 — binning and composite tokenisation (METHODS.md §2.1).

Emits BOTH the composite token (for B-flat) and the per-feature bin indices (for
B-fact / B-soft / B-wass), as DATA.md requires.

RESERVED OUTLIER BINS ARE INSIDE THE BIN BUDGET. METHODS.md fixes the vocabulary
at 16,384 = 16 x 16 x 16 x 2 x 2 and also asks for dedicated out-of-range bins;
both can only hold if the reserved bins come out of the 16, not in addition. So:

    two-sided feature (dp, level):  bin 0 = below p1, bin n-1 = above p99,
                                    bins 1..n-2 = interior quantile bins
    one-sided feature (v, dt):      bin n-1 = above p99,
                                    bins 0..n-2 = interior equal-width-on-log bins

This is the interpretation the vocabulary size forces, and it is what makes the
reserved bins behave exactly like `UNK` in the Cotterell et al. sense — a small
number of coarse, high-probability-mass symbols that absorb whatever the
calibration window did not cover. `outlier_report()` measures the resulting mass,
per feature and per venue, which is the Week-2 diagnostic for BRIEF.md §2(a).

Bin edges are fit on the SOURCE venue calibration window ONLY and then applied
unchanged to the target venue. That frozen-tokenizer application is the A0
condition; refitting on the target is what A1 will do.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import (REPO, assets, calibration_range, date_range,
                     load_config, path, tier_of)

TIER_INDEX = {"low": 0, "medium": 1, "high": 2}
TWO_SIDED = {"dp", "level"}


# --------------------------------------------------------------------------- fitting
def _calibration_files(cfg: dict) -> list:
    """Feature files the bin edges are fit on: SOURCE venue, calibration window only."""
    src = cfg["source_venue"]
    out = []
    for asset in assets(cfg):
        for day in calibration_range(cfg):
            f = path(cfg, "processed", "features", src, asset, f"{day.isoformat()}.parquet")
            if f.exists():
                out.append((asset, day.isoformat(), f))
    return out


def _inclusion_probability(cfg: dict, files: list) -> float:
    """One global probability so the calibration sample is uniform BY EVENT.

    A per-symbol-day cap silently reweights the population toward quiet assets and
    moves the fitted percentiles off the true pooled distribution — that is what put
    the reserved tails at 0.43% instead of 1%. Sampling every event with the same
    probability keeps the fitted quantiles unbiased for the pooled event stream.
    """
    total = sum(pd.read_parquet(f, columns=["dt"]).shape[0] for _, _, f in files)
    target = int(cfg["tokenizer"]["calibration_target_events"])
    p = min(1.0, target / max(total, 1))
    print(f"[tokenize] calibration: {total:,} source events, target {target:,} "
          f"-> uniform inclusion p={p:.4f}")
    return p


def _values_for_fit(cfg: dict, feature: str, files: list, p: float) -> np.ndarray:
    """Uniform-by-event subsample of the source-venue calibration window.

    The RNG is re-seeded per (asset, date) from the config seed, so the sample is
    reproducible and independent of iteration order.
    """
    seed0 = int(cfg["tokenizer"]["calibration_seed"])
    chunks = []
    for asset, day, f in files:
        x = pd.read_parquet(f, columns=[feature])[feature].to_numpy()
        if feature == "dt":
            x = x[1:]                      # first event of a day has no predecessor
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        if p < 1.0:
            rng = np.random.default_rng(
                [seed0, abs(hash((asset, day))) % (2 ** 31)])
            x = x[rng.random(x.size) < p]
        if x.size:
            chunks.append(x.astype("float64"))
    if not chunks:
        raise RuntimeError(f"no source-venue features found to fit '{feature}'")
    return np.concatenate(chunks)


def fit_edges(cfg: dict) -> dict:
    tk = cfg["tokenizer"]
    nb = tk["bins"]
    up, lo = float(tk["outliers"]["upper_pct"]), float(tk["outliers"]["lower_pct"])
    floor = float(cfg["event"]["dt_floor_seconds"])
    spec = {"dp": nb["dp"], "v": nb["v"], "dt": nb["dt"], "level": tk["level_bins"]}
    edges: dict[str, dict] = {}
    files = _calibration_files(cfg)
    p_incl = _inclusion_probability(cfg, files)

    for feat, n in spec.items():
        x = _values_for_fit(cfg, feat, files, p_incl)
        scheme = tk["binning"][feat]
        two = feat in TWO_SIDED

        hi = float(np.percentile(x, up))
        lowcut = float(np.percentile(x, lo)) if two else None

        if two:
            interior = x[(x >= lowcut) & (x <= hi)]
            n_int = n - 2                                # bins 1..n-2
        else:
            interior = x[x <= hi]
            n_int = n - 1                                # bins 0..n-2

        if scheme == "quantile":
            qs = np.linspace(0, 100, n_int + 1)[1:-1]
            cuts = np.percentile(interior, qs)
        elif scheme == "equal_width_log":
            z = interior if feat == "v" else np.log(np.maximum(interior, floor))
            cuts = np.linspace(z.min(), z.max(), n_int + 1)[1:-1]
            if feat != "v":
                cuts = np.exp(cuts)
        else:
            raise ValueError(f"unknown binning scheme {scheme!r}")

        cuts = np.unique(np.asarray(cuts, dtype="float64"))
        if len(cuts) != n_int - 1:
            print(f"  [warn] {feat}: {n_int - 1} interior cuts expected, "
                  f"{len(cuts)} unique -> degenerate bins collapsed")

        edges[feat] = {
            "n_bins": int(n), "scheme": scheme, "two_sided": bool(two),
            "lower_cut": lowcut, "upper_cut": hi,
            "interior_cuts": cuts.tolist(),
            "n_fit": int(x.size),
            "fit_min": float(x.min()), "fit_max": float(x.max()),
        }
        rng_txt = f"[{lowcut:.6g}, {hi:.6g}]" if two else f"(-inf, {hi:.6g}]"
        print(f"[tokenize] fit {feat:6} n={n:2d} {scheme:16} interior {rng_txt} "
              f"from {x.size:,} samples")

    return {
        "fit_on": {"venue": cfg["source_venue"],
                   "dates": [cfg["dates"]["start"], cfg["dates"]["end"]],
                   "assets": assets(cfg)},
        "size_measure": cfg["event"].get("size_measure", "quote_notional"),
        "sampling": tk.get("calibration_sampling", "uniform_by_event"),
        "inclusion_probability": p_incl,
        "target_events": int(tk["calibration_target_events"]),
        "seed": int(tk["calibration_seed"]),
        "features": edges,
    }


# --------------------------------------------------------------------------- applying
def apply_edges(x: np.ndarray, spec: dict, feature: str, dt_floor: float) -> np.ndarray:
    """Map raw values to bin indices, reserving the edge bins for out-of-range."""
    n = spec["n_bins"]
    cuts = np.asarray(spec["interior_cuts"], dtype="float64")
    x = np.asarray(x, dtype="float64")
    if feature == "dt":
        x = np.maximum(x, dt_floor)

    idx = np.empty(x.shape, dtype="int16")
    if spec["two_sided"]:
        interior = np.searchsorted(cuts, x, side="right") + 1     # -> 1..n-2
        idx[:] = np.clip(interior, 1, n - 2)
        idx[x < spec["lower_cut"]] = 0
        idx[x > spec["upper_cut"]] = n - 1
    else:
        interior = np.searchsorted(cuts, x, side="right")         # -> 0..n-2
        idx[:] = np.clip(interior, 0, n - 2)
        idx[x > spec["upper_cut"]] = n - 1
    return idx


def is_outlier_bin(idx: np.ndarray, spec: dict) -> np.ndarray:
    n = spec["n_bins"]
    return (idx == n - 1) | (idx == 0) if spec["two_sided"] else (idx == n - 1)


def composite(i_a, i_s, i_dp, i_v, i_dt, nb) -> np.ndarray:
    """METHODS.md §2.1 mixed-radix composition."""
    return (i_a.astype("int32") * (nb["side"] * nb["dp"] * nb["v"] * nb["dt"])
            + i_s.astype("int32") * (nb["dp"] * nb["v"] * nb["dt"])
            + i_dp.astype("int32") * (nb["v"] * nb["dt"])
            + i_v.astype("int32") * nb["dt"]
            + i_dt.astype("int32"))


def run(cfg: dict, refit: bool = False) -> dict:
    tokdir = path(cfg, "processed", "tokenizer")
    tokdir.mkdir(parents=True, exist_ok=True)
    ef = tokdir / f"edges_{cfg['source_venue']}.json"
    if refit or not ef.exists():
        ef.write_text(json.dumps(fit_edges(cfg), indent=1))
        print(f"[tokenize] wrote {ef.relative_to(REPO)}")
    spec = json.loads(ef.read_text())
    feats = spec["features"]
    nb = cfg["tokenizer"]["bins"]
    floor = float(cfg["event"]["dt_floor_seconds"])
    tiers = tier_of(cfg)
    venues = [cfg["source_venue"], cfg["target_venue"]]

    for vi, vname in enumerate(venues):
        for asset in assets(cfg):
            out_dir = path(cfg, "processed", "tokens", vname, asset)
            out_dir.mkdir(parents=True, exist_ok=True)
            for day in date_range(cfg):
                d = day.isoformat()
                fi = path(cfg, "processed", "features", vname, asset, f"{d}.parquet")
                out = out_dir / f"{d}.parquet"
                if out.exists() or not fi.exists():
                    continue
                df = pd.read_parquet(fi, columns=["ts_ms", "dt", "v", "dp", "level",
                                                  "action", "side"])
                i_dt = apply_edges(df["dt"].to_numpy(), feats["dt"], "dt", floor)
                i_v = apply_edges(df["v"].to_numpy(), feats["v"], "v", floor)
                i_dp = apply_edges(df["dp"].to_numpy(), feats["dp"], "dp", floor)
                i_lv = apply_edges(df["level"].to_numpy(), feats["level"], "level", floor)
                i_a = df["action"].to_numpy().astype("int16")
                i_s = df["side"].to_numpy().astype("int16")

                pd.DataFrame({
                    "ts_ms": df["ts_ms"].to_numpy(),
                    "i_dt": i_dt, "i_v": i_v, "i_dp": i_dp,
                    "i_a": i_a, "i_s": i_s,
                    "i_level": i_lv,
                    "i_liq": np.full(len(df), TIER_INDEX[tiers[asset]], dtype="int8"),
                    "i_venue": np.full(len(df), vi, dtype="int8"),
                    "token": composite(i_a, i_s, i_dp, i_v, i_dt, nb).astype("int32"),
                }).to_parquet(out, index=False, compression="zstd")
            print(f"[tokenize] {vname}/{asset}", flush=True)
    return spec


# --------------------------------------------------------------------------- diagnostic
def outlier_report(cfg: dict) -> pd.DataFrame:
    """Share of mass falling in the source tokenizer's RESERVED out-of-range bins,
    per feature and venue. Tests the BRIEF.md §2(a) `UNK` mechanism directly:
    reserved bins are few and coarse, so extra foreign mass landing there is cheap
    to predict and can FLATTER the target venue's perplexity rather than penalise it.

    Calibration sets the source venue's expectation: ~1% per reserved tail.
    """
    spec = json.loads((path(cfg, "processed", "tokenizer")
                       / f"edges_{cfg['source_venue']}.json").read_text())["features"]
    tiers = tier_of(cfg)
    per_asset = []
    for vname in (cfg["source_venue"], cfg["target_venue"]):
        for asset in assets(cfg):
            acc = {f: [0, 0, 0] for f in ["dt", "v", "dp", "level"]}   # lower, upper, total
            for day in date_range(cfg):
                f = path(cfg, "processed", "tokens", vname, asset, f"{day.isoformat()}.parquet")
                if not f.exists():
                    continue
                t = pd.read_parquet(f, columns=["i_dt", "i_v", "i_dp", "i_level"])
                for feat, col in [("dt", "i_dt"), ("v", "i_v"),
                                  ("dp", "i_dp"), ("level", "i_level")]:
                    n = spec[feat]["n_bins"]
                    idx = t[col].to_numpy()
                    acc[feat][0] += int((idx == 0).sum()) if spec[feat]["two_sided"] else 0
                    acc[feat][1] += int((idx == n - 1).sum())
                    acc[feat][2] += int(idx.size)
            for feat, (lo, hi, tot) in acc.items():
                if tot:
                    per_asset.append({"venue": vname, "asset": asset, "tier": tiers[asset],
                                      "feature": feat,
                                      "lower_outlier_pct": 100.0 * lo / tot,
                                      "upper_outlier_pct": 100.0 * hi / tot,
                                      "total_outlier_pct": 100.0 * (lo + hi) / tot,
                                      "events": tot})
    pa = pd.DataFrame(per_asset)

    # Event-weighted (what the model actually sees) and equal-asset-weighted (removes
    # the venue asset-mix difference). Reserved-bin mass is strongly liquidity
    # dependent -- low-tier assets put far more depth mass in the reserved tails --
    # so the two venues having different event mixes could by itself move the
    # event-weighted number. Reporting both separates venue effect from mix effect.
    def _agg(g):
        w = g["events"].sum()
        return pd.Series({
            "event_weighted_pct": float((g.total_outlier_pct * g.events).sum() / w),
            "equal_asset_weighted_pct": float(g.total_outlier_pct.mean()),
        })

    df = pa.groupby(["venue", "feature"], as_index=False).apply(_agg, include_groups=False)
    s, t = cfg["source_venue"], cfg["target_venue"]
    piv = df.pivot(index="feature", columns="venue",
                   values=["event_weighted_pct", "equal_asset_weighted_pct"])
    out = pd.DataFrame({
        "feature": piv.index,
        f"{s}_evtw": piv[("event_weighted_pct", s)].values,
        f"{t}_evtw": piv[("event_weighted_pct", t)].values,
        "ratio_evtw": piv[("event_weighted_pct", t)].values
        / np.where(piv[("event_weighted_pct", s)].values == 0, np.nan,
                   piv[("event_weighted_pct", s)].values),
        f"{s}_eqw": piv[("equal_asset_weighted_pct", s)].values,
        f"{t}_eqw": piv[("equal_asset_weighted_pct", t)].values,
        "ratio_eqw": piv[("equal_asset_weighted_pct", t)].values
        / np.where(piv[("equal_asset_weighted_pct", s)].values == 0, np.nan,
                   piv[("equal_asset_weighted_pct", s)].values),
    })
    return pa, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), refit=a.refit)
