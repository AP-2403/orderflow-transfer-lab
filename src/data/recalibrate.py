"""Target-venue tokenizer recalibration (METHODS.md §2.2) — the A1..A4 tokenizer.

"Target-recalibrated" means: refit the bin edges on TARGET-venue data using the
IDENTICAL procedure and the IDENTICAL bin counts, then re-tokenize the target. Bin
indices keep their ordinal meaning (bin 3 is still the 3rd quantile) but map to
different numeric ranges. This is the market analogue of swapping a vocabulary
between languages while keeping the model body.

That ordinal-alignment assumption is the load-bearing one behind the whole
decomposition, and METHODS.md §2.2 says so explicitly. A1 exists precisely to test
it: recalibrated tokenizer with everything frozen. If A1 is bad and A2 is good, the
index-order alignment alone was not enough and the embeddings had to move.

Two properties this must preserve, or Study A is measuring the wrong thing:

  * Same procedure. Quantile binning for the price features, equal-width-on-log for
    v and dt, same outlier percentiles, same reserved-bin layout. Only the DATA the
    edges are fit on changes.
  * Same calibration WINDOW. The source edges were fit on the first 30 days of the
    source venue; the target edges are fit on the first 30 days of the *target*
    venue, same calendar dates. Fitting on a different window would confound venue
    with period, which is exactly what DATA.md's identical-dates design avoids.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import REPO, assets, date_range, load_config, path, tier_of
from .tokenize import (TIER_INDEX, _calibration_files, _inclusion_probability,
                       _values_for_fit, apply_edges, composite, fit_edges)


def fit_target_edges(cfg: dict) -> dict:
    """Refit bin edges on the TARGET venue, identical procedure to the source."""
    tgt = cfg["target_venue"]
    # `fit_edges` reads the source venue from cfg; swap it for the fit, then restore.
    orig = cfg["source_venue"]
    cfg["source_venue"] = tgt
    try:
        spec = fit_edges(cfg)
    finally:
        cfg["source_venue"] = orig
    spec["fit_on"]["venue"] = tgt
    spec["recalibrated"] = True
    spec["note"] = ("target-recalibrated per METHODS.md §2.2: same procedure, same "
                    "bin counts, same calendar window, target-venue data")
    return spec


def apply_to_venue(cfg: dict, spec: dict, venue: str, out_subdir: str):
    """Tokenize `venue` under `spec`'s edges into processed/<out_subdir>/."""
    feats = spec["features"]
    nb = cfg["tokenizer"]["bins"]
    floor = float(cfg["event"]["dt_floor_seconds"])
    tiers = tier_of(cfg)
    vi = [cfg["source_venue"], cfg["target_venue"]].index(venue)
    n = 0
    for asset in assets(cfg):
        od = path(cfg, "processed", out_subdir, venue, asset)
        od.mkdir(parents=True, exist_ok=True)
        for day in date_range(cfg):
            d = day.isoformat()
            fi = path(cfg, "processed", "features", venue, asset, f"{d}.parquet")
            out = od / f"{d}.parquet"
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
                "i_dt": i_dt, "i_v": i_v, "i_dp": i_dp, "i_a": i_a, "i_s": i_s,
                "i_level": i_lv,
                "i_liq": np.full(len(df), TIER_INDEX[tiers[asset]], dtype="int8"),
                "i_venue": np.full(len(df), vi, dtype="int8"),
                "token": composite(i_a, i_s, i_dp, i_v, i_dt, nb).astype("int32"),
            }).to_parquet(out, index=False, compression="zstd")
            n += 1
    return n


def edge_shift_report(cfg, src_spec, tgt_spec) -> pd.DataFrame:
    """How far the edges actually moved.

    If the recalibrated edges are nearly identical to the source ones, A1 and A0 are
    near-duplicates and the decomposition has little room to separate them — worth
    knowing before reading the A-matrix, not after.
    """
    rows = []
    for f in ("dt", "v", "dp", "level"):
        a = np.asarray(src_spec["features"][f]["interior_cuts"], dtype=float)
        b = np.asarray(tgt_spec["features"][f]["interior_cuts"], dtype=float)
        k = min(len(a), len(b))
        a, b = a[:k], b[:k]
        denom = np.maximum(np.abs(a), 1e-12)
        rows.append({
            "feature": f,
            "src_upper_cut": src_spec["features"][f]["upper_cut"],
            "tgt_upper_cut": tgt_spec["features"][f]["upper_cut"],
            "median_abs_rel_shift": float(np.median(np.abs(b - a) / denom)),
            "max_abs_rel_shift": float(np.max(np.abs(b - a) / denom)),
        })
    return pd.DataFrame(rows)


def main(cfg_path="configs/data_dev.yaml"):
    cfg = load_config(cfg_path)
    tokdir = path(cfg, "processed", "tokenizer")
    tokdir.mkdir(parents=True, exist_ok=True)
    tgt = cfg["target_venue"]
    ef = tokdir / f"edges_{tgt}_recal.json"

    if not ef.exists():
        print(f"[recal] fitting target edges on {tgt} (same window, same procedure)")
        spec = fit_target_edges(cfg)
        ef.write_text(json.dumps(spec, indent=1))
    spec = json.loads(ef.read_text())
    src_spec = json.loads((tokdir / f"edges_{cfg['source_venue']}.json").read_text())

    rep = edge_shift_report(cfg, src_spec, spec)
    print("\n[recal] how far the edges moved (source -> target recalibration):")
    print(rep.to_string(index=False, float_format=lambda v: f"{v:12.5g}"))
    rep.to_csv(REPO / "results" / "gate" / "recalibration_edge_shift.csv", index=False)

    n = apply_to_venue(cfg, spec, tgt, "tokens_recal")
    print(f"\n[recal] tokenized {n} {tgt} symbol-days under recalibrated edges "
          f"-> processed/tokens_recal/{tgt}/")
    return spec, rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    main(ap.parse_args().config)
