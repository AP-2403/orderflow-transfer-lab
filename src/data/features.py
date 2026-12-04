"""Stage 4 — scale-invariant features (METHODS.md §1).

    dt_t     interarrival seconds since previous order event   (floored, see config)
    v_t      log(1 + V_t), V_t = total base size of the event
    dp_t     (p_event - mid_pre) / mid_pre        signed depth, unitless (bps x 1e-4)
    level_t  (mid_pre - p_0) / p_0                relative to the UTC daily anchor
    a_t      action: 0 single fill, 1 sweep       (decision 1)
    s_t      side:   0 buy-taker, 1 sell-taker

DECISION 3 — the daily anchor p_0 is the first mid estimate at or after 00:00:00
UTC (config `anchor`). Crypto trades 24/7 and has no session open, so the anchor is
a convention rather than a market event; the reasoning for choosing UTC midnight is
in STATUS.md. It is applied identically on both venues, which is what matters for
Study A. `level_t` is therefore discontinuous at midnight UTC by construction —
the same discontinuity TradeFM's feature has at the equity session open.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import assets, date_range, load_config, path

COLUMNS = ["ts_ms", "dt", "v", "dp", "level", "action", "side",
           "price", "mid_pre", "qty", "notional"]


def build_day(ev: pd.DataFrame, mid: pd.DataFrame,
              size_measure: str = "quote_notional") -> pd.DataFrame:
    if len(ev) != len(mid):
        raise ValueError(f"event/midprice length mismatch: {len(ev)} vs {len(mid)}")
    if not np.array_equal(ev["ts_ms"].to_numpy(), mid["ts_ms"].to_numpy()):
        raise ValueError("event/midprice timestamps are not aligned")

    mp = mid["mid_pre"].to_numpy()
    p = ev["price"].to_numpy()
    qty = ev["qty"].to_numpy()
    p0 = mp[0]                                  # anchor: first mid estimate of the UTC day
    notional = p * qty

    # DECISION 4 — see configs/data_dev.yaml `event.size_measure`. Base-unit sizes
    # are not comparable across crypto assets (255,474x spread in median size across
    # the dev slice, vs 3x for quote notional), which collapses the shared size
    # vocabulary into an asset identifier. Divergence from METHODS.md §1, logged.
    if size_measure == "quote_notional":
        V = notional
    elif size_measure == "base_units":
        V = qty
    else:
        raise ValueError(f"unknown size_measure {size_measure!r}")

    out = pd.DataFrame({
        "ts_ms": ev["ts_ms"].to_numpy(),
        "dt": mid["dt_s"].to_numpy().astype("float32"),
        "v": np.log1p(V).astype("float32"),
        "dp": ((p - mp) / mp).astype("float32"),
        "level": ((mp - p0) / p0).astype("float32"),
        "action": ev["action"].to_numpy().astype("int8"),
        "side": ev["aggressor"].to_numpy().astype("int8"),
        "price": p.astype("float64"),
        "mid_pre": mp.astype("float64"),
        "qty": qty.astype("float64"),
        "notional": notional.astype("float64"),
    })
    # dt[0] is 0 by construction (no predecessor within the day). Excluded from the
    # tokenizer fit and flagged rather than silently binned as an outlier.
    out.attrs["first_event_dt_is_undefined"] = True
    return out


def run(cfg: dict) -> None:
    recs = []
    size_measure = cfg["event"].get("size_measure", "quote_notional")
    print(f"[features] size_measure = {size_measure}")
    for vname in (cfg["source_venue"], cfg["target_venue"]):
        for asset in assets(cfg):
            out_dir = path(cfg, "processed", "features", vname, asset)
            out_dir.mkdir(parents=True, exist_ok=True)
            for day in date_range(cfg):
                d = day.isoformat()
                fe = path(cfg, "processed", "normalized", vname, asset, f"{d}.parquet")
                fm = path(cfg, "processed", "midprice", vname, asset, f"{d}.parquet")
                out = out_dir / f"{d}.parquet"
                if out.exists() or not (fe.exists() and fm.exists()):
                    continue
                df = build_day(pd.read_parquet(fe), pd.read_parquet(fm), size_measure)
                df.to_parquet(out, index=False, compression="zstd")
                recs.append({
                    "venue": vname, "asset": asset, "date": d, "events": int(len(df)),
                    "dt_median": float(np.median(df["dt"][1:])) if len(df) > 1 else None,
                    "dp_abs_median_bps": float(np.median(np.abs(df["dp"])) * 1e4),
                    "v_mean": float(df["v"].mean()),
                })
            print(f"[features] {vname}/{asset}", flush=True)
    path(cfg, "processed", "manifest_features.json").write_text(json.dumps(recs, indent=1))
    print(f"[features] {len(recs)} symbol-days")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    a = ap.parse_args()
    run(load_config(a.config))
