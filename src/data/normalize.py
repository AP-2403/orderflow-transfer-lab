"""Stage 2 — unify venue schemas into one canonical event stream.

Two things happen here that the rest of the pipeline depends on, and both are
places where a silent error would invalidate Study A rather than crash it.

1. RE-PARTITION ONTO TRUE UTC DAYS. Binance archives are cut on UTC midnight;
   OKX archives are cut on UTC+8 midnight. Pairing same-named files would compare
   an 8-hour-shifted window across venues and inject a time-of-day confound into
   every cross-venue number. The filename is never trusted: events are sliced by
   actual timestamp into true UTC days.

2. AGGREGATE FILLS INTO ORDER EVENTS on a common 1 ms grid (config decision 1).
   Raw fills are not a usable event stream: 83.8% of consecutive Binance fills
   share a timestamp even at microsecond resolution, versus 64.2% on OKX, so an
   interarrival feature built on raw fills would be mostly zeros at a
   venue-dependent rate. Consecutive fills sharing (millisecond, aggressor side)
   are collapsed into one order event.

Canonical output, one parquet per (venue, asset, utc_date):
    ts_ms     int64    UTC milliseconds
    price     float64  size-weighted mean fill price of the order event
    qty       float64  total base-currency size
    n_fills   int32    fills collapsed into this event
    aggressor int8     0 = buy-taker, 1 = sell-taker      -> s_t
    action    int8     0 = single fill, 1 = sweep         -> a_t
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import OrderedDict

import numpy as np
import pandas as pd

from .common import (REPO, assets, date_range, get_venue, load_config, path,
                     source_files_for_utc_day, utc_day_bounds_us)


class _FileCache:
    """Holds the last few parsed archive files. Days are processed in order, so a
    venue needing files (D, D+1) reuses D+1 as the next day's D."""

    def __init__(self, maxsize=3):
        self.d = OrderedDict()
        self.maxsize = maxsize

    def get(self, key, loader):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        val = loader()
        self.d[key] = val
        self.d.move_to_end(key)
        while len(self.d) > self.maxsize:
            self.d.popitem(last=False)
        return val


def _assert_schema(df: pd.DataFrame, tag: str) -> None:
    if df.empty:
        return
    if not np.isfinite(df["price"]).all() or (df["price"] <= 0).any():
        raise ValueError(f"{tag}: non-positive or non-finite price")
    if not np.isfinite(df["qty"]).all() or (df["qty"] <= 0).any():
        raise ValueError(f"{tag}: non-positive or non-finite qty")
    if not df["aggressor"].isin([0, 1]).all():
        raise ValueError(f"{tag}: aggressor outside {{0,1}}")


def _aggregate(df: pd.DataFrame, grid_ms: int, do_agg: bool) -> pd.DataFrame:
    """Collapse consecutive fills sharing (grid slot, aggressor) into order events."""
    ts_ms = (df["ts_us"].to_numpy() // (1000 * grid_ms)) * grid_ms
    aggr = df["aggressor"].to_numpy()
    price = df["price"].to_numpy()
    qty = df["qty"].to_numpy()

    if not do_agg:
        return pd.DataFrame({"ts_ms": ts_ms, "price": price, "qty": qty,
                             "n_fills": np.ones(len(df), dtype="int32"),
                             "aggressor": aggr.astype("int8"),
                             "action": np.zeros(len(df), dtype="int8")})

    # Run id increments whenever (ts_ms, aggressor) changes between neighbours.
    new = np.empty(len(df), dtype=bool)
    new[0] = True
    new[1:] = (ts_ms[1:] != ts_ms[:-1]) | (aggr[1:] != aggr[:-1])
    gid = np.cumsum(new) - 1
    ngroups = int(gid[-1]) + 1

    notional = price * qty
    tot_qty = np.bincount(gid, weights=qty, minlength=ngroups)
    tot_not = np.bincount(gid, weights=notional, minlength=ngroups)
    n_fills = np.bincount(gid, minlength=ngroups).astype("int32")
    idx0 = np.flatnonzero(new)

    return pd.DataFrame({
        "ts_ms": ts_ms[idx0],
        "price": tot_not / tot_qty,          # size-weighted mean fill price
        "qty": tot_qty,
        "n_fills": n_fills,
        "aggressor": aggr[idx0].astype("int8"),
        "action": (n_fills > 1).astype("int8"),
    })


def run(cfg: dict) -> list[dict]:
    quote = cfg["quote"]
    days = date_range(cfg)
    grid = int(cfg["event"]["time_grid_ms"])
    do_agg = bool(cfg["event"]["aggregate_same_ms_same_side"])
    recs: list[dict] = []

    for vname in (cfg["source_venue"], cfg["target_venue"]):
        venue = get_venue(cfg, vname)
        for asset in assets(cfg):
            cache = _FileCache()
            raw_dir = path(cfg, "raw", vname, f"{asset}{quote}")
            out_dir = path(cfg, "processed", "normalized", vname, asset)
            out_dir.mkdir(parents=True, exist_ok=True)

            for day in days:
                out = out_dir / f"{day.isoformat()}.parquet"
                if out.exists():
                    recs.append({"venue": vname, "asset": asset, "date": day.isoformat(),
                                 "status": "cached"})
                    continue

                frames = []
                for fd in source_files_for_utc_day(venue, day):
                    zp = raw_dir / venue.local_name(asset, quote, fd)
                    if not zp.exists():
                        continue
                    frames.append(cache.get((vname, asset, fd),
                                            lambda zp=zp: venue.read(zp, asset)))
                if not frames:
                    recs.append({"venue": vname, "asset": asset, "date": day.isoformat(),
                                 "status": "no-source-file"})
                    continue

                df = pd.concat(frames, ignore_index=True)
                _assert_schema(df, f"{vname}/{asset}/{day}")

                lo, hi = utc_day_bounds_us(day)
                df = df[(df["ts_us"] >= lo) & (df["ts_us"] < hi)]
                if df.empty:
                    recs.append({"venue": vname, "asset": asset, "date": day.isoformat(),
                                 "status": "empty-after-utc-slice"})
                    continue
                df = df.sort_values("ts_us", kind="stable").reset_index(drop=True)

                n_fills_in = len(df)
                ev = _aggregate(df, grid, do_agg)
                ev.to_parquet(out, index=False, compression="zstd")

                # Coverage: what fraction of the UTC day actually contains events.
                span_h = (ev["ts_ms"].iloc[-1] - ev["ts_ms"].iloc[0]) / 3.6e6
                recs.append({
                    "venue": vname, "asset": asset, "date": day.isoformat(),
                    "status": "ok", "fills": int(n_fills_in), "events": int(len(ev)),
                    "compression": round(n_fills_in / len(ev), 3),
                    "sweep_share": round(float(ev["action"].mean()), 4),
                    "buy_share": round(float(1 - ev["aggressor"].mean()), 4),
                    "span_hours": round(float(span_h), 2),
                })
            print(f"[normalize] {vname}/{asset}: {len(days)} days", flush=True)

    man = path(cfg, "processed", "manifest_normalize.json")
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps(recs, indent=1))
    ok = [r for r in recs if r.get("status") == "ok"]
    if ok:
        print(f"[normalize] {len(ok)} symbol-days, "
              f"{sum(r['events'] for r in ok):,} order events "
              f"from {sum(r['fills'] for r in ok):,} fills")
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    a = ap.parse_args()
    run(load_config(a.config))
