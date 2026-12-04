"""Pack tokenized sequences into flat memory-mappable arrays per split.

Everything downstream (model training and all three controls) reads the same
packed arrays, so the model and its baselines see byte-identical data. That
equality is the whole point of the Week-3 gate: if the controls were fitted on a
differently-assembled view of the data the comparison would not mean anything.

Layout, per (split, venue):
    token.npy   int16   composite trade token, 0..16383
    liq.npy     int8    liquidity tier index
    venue.npy   int8    venue index
    level.npy   int8    price-level bin, 0..31
    seq.npy     int32   sequence id, contiguous from 0
    starts.npy  int64   index of each sequence's first event, plus a final sentinel

Targets are never materialised: the next-token target at position t is token[t+1]
within the same sequence, and sequence boundaries come from `starts`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

from src.data.common import REPO, assets, load_config, path


def _dates(cfg_t, key):
    a, b = cfg_t["split"][key]
    a, b = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    return {(a + dt.timedelta(days=i)).isoformat() for i in range((b - a).days + 1)}


def _ms_bounds(cfg_t, split):
    """[lo, hi) epoch-ms for a split. Splits are contiguous date ranges, so this can
    be pushed down into the parquet reader instead of materialising a date column."""
    a, b = cfg_t["split"][split]
    lo = pd.Timestamp(a, tz="UTC").value // 1_000_000
    hi = (pd.Timestamp(b, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000
    return int(lo), int(hi)


def _asset_shard(f, lo, hi, chunk_days=30):
    """Arrays for one (venue, asset) inside [lo, hi), read in time chunks.

    Streams the parquet in bounded time windows rather than reading the whole
    asset. BTC over the 181-day train split is ~85 M events; materialising that as
    one DataFrame is what drove the first implementation into swap.

    Sequence boundaries are found vectorised from seq_id changes — the previous
    per-sequence `groupby` loop cost pandas overhead 1.7 M times.
    """
    import pyarrow.parquet as pq
    cols = ["token", "i_liq", "i_venue", "i_level", "seq_id", "pos", "ts_ms"]
    step = chunk_days * 86_400_000
    out = []
    for c0 in range(lo, hi, step):
        c1 = min(c0 + step, hi)
        t = pq.read_table(f, columns=cols,
                          filters=[("ts_ms", ">=", c0), ("ts_ms", "<", c1)])
        if t.num_rows == 0:
            continue
        df = t.to_pandas()
        del t
        df = df.sort_values(["seq_id", "pos"], kind="stable")
        sid = df["seq_id"].to_numpy()
        newseq = np.empty(len(sid), dtype=bool)
        newseq[0] = True
        newseq[1:] = sid[1:] != sid[:-1]
        st = np.flatnonzero(newseq)
        lens = np.diff(np.r_[st, len(sid)])
        keep = lens >= 2                      # need >=1 (input, target) pair
        if not keep.any():
            del df
            continue
        # row mask for the kept sequences
        mask = np.zeros(len(sid), dtype=bool)
        for s0, L in zip(st[keep], lens[keep]):
            mask[s0:s0 + L] = True
        out.append((
            df["token"].to_numpy(dtype="int16")[mask],
            df["i_liq"].to_numpy(dtype="int8")[mask],
            df["i_venue"].to_numpy(dtype="int8")[mask],
            df["i_level"].to_numpy(dtype="int8")[mask],
            lens[keep].astype("int64"),
        ))
        del df
    if not out:
        return None
    return tuple(np.concatenate([o[i] for o in out]) for i in range(4)) + \
           (np.concatenate([o[4] for o in out]),)


def pack_split(cfg_d, cfg_t, split: str, venue: str, out_root):
    """Pack one (split, venue), writing incrementally with bounded memory.

    Two passes over per-asset shards: the first collects shards to a scratch dir one
    asset at a time, the second streams them into memory-mapped outputs. Peak memory
    is one asset-shard, not one whole split — the original held every sequence of the
    split in Python lists and concatenated at the end, which for train/binance meant
    ~850 M events resident and drove the machine 8.8 GB into swap.
    """
    lo, hi = _ms_bounds(cfg_t, split)
    od = out_root / split / venue
    od.mkdir(parents=True, exist_ok=True)
    scratch = od / "_shards"
    scratch.mkdir(exist_ok=True)

    shard_files, total_ev, total_seq = [], 0, 0
    for asset in assets(cfg_d):
        f = path(cfg_d, "processed", cfg_t.get("sequences_dir", "sequences"), venue, f"{asset}.parquet")
        if not f.exists():
            continue
        sh = _asset_shard(f, lo, hi)
        if sh is None:
            continue
        tok, liq, ven, lvl, lens = sh
        sp = scratch / f"{asset}.npz"
        np.savez(sp, token=tok, liq=liq, venue=ven, level=lvl, lens=lens)
        shard_files.append(sp)
        total_ev += int(tok.size)
        total_seq += int(lens.size)
        del sh, tok, liq, ven, lvl, lens
    if not shard_files:
        raise RuntimeError(f"no data for split={split} venue={venue}")

    from numpy.lib.format import open_memmap
    mm = {k: open_memmap(od / f"{k}.npy", mode="w+", dtype=dt, shape=(total_ev,))
          for k, dt in (("token", "int16"), ("liq", "int8"),
                        ("venue", "int8"), ("level", "int8"), ("seq", "int32"))}
    starts = np.empty(total_seq + 1, dtype="int64")
    off = sid = 0
    for sp in shard_files:
        z = np.load(sp)
        tok = z["token"]; L = z["lens"]
        k = tok.size
        mm["token"][off:off + k] = tok
        mm["liq"][off:off + k] = z["liq"]
        mm["venue"][off:off + k] = z["venue"]
        mm["level"][off:off + k] = z["level"]
        mm["seq"][off:off + k] = np.repeat(
            np.arange(sid, sid + L.size, dtype="int32"), L)
        starts[sid:sid + L.size] = off + np.r_[0, np.cumsum(L)[:-1]]
        off += k; sid += L.size
        z.close(); sp.unlink()
    starts[total_seq] = off
    assert off == total_ev, f"{off} != {total_ev}"
    for v in mm.values():
        v.flush()
    np.save(od / "starts.npy", starts)
    scratch.rmdir()
    return {"split": split, "venue": venue, "events": int(total_ev),
            "sequences": int(total_seq),
            "dates": [cfg_t["split"][split][0], cfg_t["split"][split][1]],
            "sequences_dir": cfg_t.get("sequences_dir", "sequences")}


def load_split(cfg_t, split: str, venue: str, mmap=True):
    """Load a packed split.

    `seq` is OPTIONAL. Nothing in training or evaluation reads it — `Batcher` and the
    controls work from `starts` — and at 4 bytes/event it would add ~6.7 GB to the
    GPU export, so `export_gpu.py` omits it. Requiring it here made the exported
    bundle unloadable, which would have failed on the first data access of a
    one-shot GPU run. It is reconstructed on demand if a caller ever needs it.
    """
    d = REPO / cfg_t["paths"]["packed"] / split / venue
    m = "r" if mmap else None
    out = {k: np.load(d / f"{k}.npy", mmap_mode=m)
           for k in ("token", "liq", "venue", "level", "starts")}
    sf = d / "seq.npy"
    if sf.exists():
        out["seq"] = np.load(sf, mmap_mode=m)
    else:
        st = np.asarray(out["starts"])
        out["seq"] = np.repeat(np.arange(len(st) - 1, dtype="int32"), np.diff(st))
    return out


def main(train_cfg="configs/train_dev.yaml"):
    import yaml
    cfg_t = yaml.safe_load(open(REPO / train_cfg))
    cfg_d = load_config(cfg_t["data_config"])
    out_root = REPO / cfg_t["paths"]["packed"]
    print(f"[pack] sequences_dir={cfg_t.get('sequences_dir','sequences')} "
          f"-> {out_root.relative_to(REPO)}")
    recs = []
    venues = sorted(set([cfg_t["train_venue"]] + cfg_t["eval_venues"]))
    for split in ("train", "val", "test"):
        for venue in venues:
            r = pack_split(cfg_d, cfg_t, split, venue, out_root)
            recs.append(r)
            print(f"[pack] {split:5} {venue:8} {r['events']:>12,} events  "
                  f"{r['sequences']:>7,} sequences  {len(r['dates'])} days")
    (out_root / "manifest.json").write_text(json.dumps(recs, indent=1))
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_dev.yaml")
    a = ap.parse_args()
    main(a.config)
