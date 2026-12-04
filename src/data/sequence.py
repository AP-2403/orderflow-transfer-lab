"""Stage 6 — chunk into fixed-length sequences and record length metadata.

Sequences are cut per (venue, asset, UTC date) — the date-asset pair of DATA.md —
at `sequence.context_events` events. The final chunk of each day is kept short
rather than dropped, and its true length recorded.

LENGTH METADATA IS THE POINT OF THIS STAGE. H3 is the claim that comparing venues
at unmatched sequence length is materially confounding, and TradeFM's Table 6 shows
a 19x spread in tokens per date-asset pair across geographies. `sequences.parquet`
carries one row per sequence with its length, its position within its day, and the
day's total event count, so the per-position and length-matched analyses in Weeks 6
can be run without touching this stage again.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import REPO, assets, date_range, load_config, path, tier_of

TOKEN_COLS = ["token", "i_dt", "i_v", "i_dp", "i_a", "i_s", "i_level", "i_liq", "i_venue"]


def run(cfg: dict, tokens_dir: str = "tokens", out_dir: str = "sequences") -> pd.DataFrame:
    """`tokens_dir` selects the tokenisation. A1-A4 read the target-recalibrated
    stream, so the same chunking must be runnable over `tokens_recal` -> the
    A0 (source-edge) and A1-A4 (recalibrated) paths differ ONLY in bin edges, and
    that is only true if the sequence chunking is byte-for-byte the same code."""
    L = int(cfg["sequence"]["context_events"])
    drop_partial = bool(cfg["sequence"]["drop_last_partial"])
    tiers = tier_of(cfg)
    meta_rows = []
    out_root = path(cfg, "processed", out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for vname in (cfg["source_venue"], cfg["target_venue"]):
        for asset in assets(cfg):
            parts, seq_id_in_venue_asset = [], 0
            for day in date_range(cfg):
                d = day.isoformat()
                f = path(cfg, "processed", tokens_dir, vname, asset, f"{d}.parquet")
                if not f.exists():
                    continue
                t = pd.read_parquet(f, columns=["ts_ms"] + TOKEN_COLS)
                n = len(t)
                if n == 0:
                    continue
                starts = np.arange(0, n, L)
                if drop_partial and len(starts) and starts[-1] + L > n:
                    starts = starts[:-1]
                for k, s0 in enumerate(starts):
                    s1 = min(s0 + L, n)
                    seq = t.iloc[s0:s1].copy()
                    seq["seq_id"] = seq_id_in_venue_asset
                    seq["pos"] = np.arange(s1 - s0, dtype="int32")
                    parts.append(seq)
                    meta_rows.append({
                        "venue": vname, "asset": asset, "tier": tiers[asset], "date": d,
                        "seq_id": seq_id_in_venue_asset,
                        "chunk_in_day": k, "n_chunks_in_day": len(starts),
                        "length": int(s1 - s0),
                        "is_full": bool(s1 - s0 == L),
                        "day_events": int(n),
                        "ts_start_ms": int(seq["ts_ms"].iloc[0]),
                        "ts_end_ms": int(seq["ts_ms"].iloc[-1]),
                        "span_s": float((seq["ts_ms"].iloc[-1] - seq["ts_ms"].iloc[0]) / 1000.0),
                    })
                    seq_id_in_venue_asset += 1
            if parts:
                od = out_root / vname
                od.mkdir(parents=True, exist_ok=True)
                pd.concat(parts, ignore_index=True).to_parquet(
                    od / f"{asset}.parquet", index=False, compression="zstd")
            print(f"[sequence] {vname}/{asset}: {seq_id_in_venue_asset} sequences", flush=True)

    meta = pd.DataFrame(meta_rows)
    meta.to_parquet(out_root / "sequences_meta.parquet", index=False)
    (out_root / "sequences_meta_summary.json").write_text(json.dumps({
        "context_events": L,
        "total_sequences": int(len(meta)),
        "by_venue": {v: {
            "sequences": int((meta.venue == v).sum()),
            "events": int(meta.loc[meta.venue == v, "length"].sum()),
            "full_sequence_share": float(meta.loc[meta.venue == v, "is_full"].mean()),
            "median_events_per_date_asset": float(
                meta.loc[meta.venue == v].groupby(["asset", "date"])["day_events"].first().median()),
        } for v in meta.venue.unique()},
    }, indent=1))
    print(f"[sequence] {len(meta)} sequences -> "
          f"{(out_root / 'sequences_meta.parquet').relative_to(REPO)}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    ap.add_argument("--tokens-dir", default="tokens")
    ap.add_argument("--out-dir", default="sequences")
    a = ap.parse_args()
    run(load_config(a.config), a.tokens_dir, a.out_dir)
