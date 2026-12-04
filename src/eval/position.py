"""Per-position NLL bucketed by context depth (METHODS.md §5.1).

Two uses, one implementation:

1.  **Week-3 debug discriminator.** If the full-data run still misses the bar with the
    learning rate still material, this separates "the model is not using context at
    all" (a wiring bug) from "the model uses context but is capacity- or
    data-limited". A model that ignores its context produces a FLAT curve: position
    1,000 is predicted no better than position 3. A working autoregressive model
    produces a monotone-ish decline, steep early and flattening late.

2.  **Week-6 machinery.** `PRE-REGISTRATION.md` requires all cross-venue NLL to be
    reported bucketed by context-position decile, and H3 is the claim that comparing
    venues at unmatched sequence length is materially confounding. Same function.

The controls are computed on the same buckets, which is what makes the diagnostic
readable: a unigram is flat BY CONSTRUCTION (it has no context), so it calibrates
what "flat" looks like on this data, and a trigram has a fixed 2-token context so it
flattens almost immediately. The model's curve is interpreted against those two.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import yaml

from src.data.common import REPO
from src.eval.controls import InterpolatedTrigram, Unigram, valid_positions
from src.model.transformer import ModelConfig, build_model
from src.train.pack import load_split
from src.train.train import Batcher, MIN_TARGET_OFFSET, run_dir_name

# Log-spaced edges: context depth matters most early, so uniform deciles would put
# nearly every bucket in a region where the curve is already flat. The top bucket is
# open-ended at 512 rather than closed at 1024 — inputs run 0..L-2, so the largest
# target offset at ctx=1024 is 1023 and a [1024, inf) bucket could never be populated.
EDGES = np.array([2, 4, 8, 16, 32, 64, 128, 256, 512])


def _bucket(offsets: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(EDGES, offsets, side="right") - 1, 0, len(EDGES) - 1)


@torch.no_grad()
def model_by_position(model, d, batch=16, max_batches=None):
    """Summed NLL and count per context-depth bucket."""
    b = Batcher(d, 1024, batch, seed=0, shuffle=False)
    nb = len(EDGES)
    tot = np.zeros(nb)
    cnt = np.zeros(nb, dtype=np.int64)
    for i, (x, y, m) in enumerate(b.epoch()):
        if max_batches and i >= max_batches:
            break
        if not m.any():
            continue
        h = model.forward_hidden(x["tok"], x["liq"], x["ven"], x["lvl"])
        B, T, dm = h.shape
        # column j holds the target at offset j+1 from the sequence start
        off = np.tile(np.arange(1, T + 1), (B, 1))
        mm = m.numpy()
        idx = torch.nonzero(m.reshape(-1), as_tuple=True)[0]
        hs = h.view(-1, dm).index_select(0, idx)
        ts = y.reshape(-1).index_select(0, idx)
        offs = off.reshape(-1)[idx.numpy()]
        for s in range(0, len(idx), 4096):
            sl = slice(s, s + 4096)
            lp = torch.nn.functional.cross_entropy(
                model.head(hs[sl]), ts[sl], reduction="none").numpy()
            bk = _bucket(offs[sl])
            np.add.at(tot, bk, 0)          # ensure dtype stability
            for k in range(len(EDGES)):
                sel = bk == k
                if sel.any():
                    tot[k] += float(lp[sel].sum())
                    cnt[k] += int(sel.sum())
    return tot, cnt


def controls_by_position(tr, ev, va, add_k=1.0):
    """Same bucketing for C1 and C4, so the model curve has a reference."""
    pos = valid_positions(ev["starts"], len(ev["token"]), 2)
    starts = np.asarray(ev["starts"])
    seq_of = np.searchsorted(starts, pos, side="right") - 1
    offs = pos - starts[seq_of] + 1
    bk = _bucket(offs)

    tgt = ev["token"][pos].astype(np.int64)
    u = Unigram(tr["token"], add_k)
    nll_u = -u.logp[tgt]

    t = InterpolatedTrigram(tr["token"], tr["starts"], add_k)
    t.fit_lambdas(va["token"], va["starts"])
    p3, p2, p1, a3, a2, _ = t._components(ev["token"], ev["starts"])
    p = t._mix(t.lam, p3, p2, p1, a3.astype(float), a2.astype(float))
    nll_t = -np.log(np.maximum(p, 1e-300))

    out = {}
    for name, v in [("C1_unigram", nll_u), ("C4_trigram", nll_t)]:
        tot = np.zeros(len(EDGES)); cnt = np.zeros(len(EDGES), dtype=np.int64)
        for k in range(len(EDGES)):
            sel = bk == k
            if sel.any():
                tot[k] = v[sel].sum(); cnt[k] = int(sel.sum())
        out[name] = (tot, cnt)
    return out


def verdict(mean_nll: np.ndarray, cnt: np.ndarray) -> dict:
    """Flat vs declining, as a number rather than an impression.

    Compares the shallowest populated bucket (context 2-3 events) against the
    deepest. A working autoregressive model gains substantially from context; one
    that ignores context gains ~nothing.
    """
    ok = cnt > 0
    ks = np.flatnonzero(ok)
    lo, hi = mean_nll[ks[0]], mean_nll[ks[-1]]
    drop = lo - hi
    return {"shallowest_bucket_nll": float(lo), "deepest_bucket_nll": float(hi),
            "context_gain_nats": float(drop),
            "reading": ("FLAT — model is not using context; suspect wiring"
                        if drop < 0.10 else
                        "DECLINING — model uses context; not a wiring bug")}


def main(cfg_path="configs/train_fullepoch.yaml", split="test", max_batches=60):
    cfg = yaml.safe_load(open(REPO / cfg_path))
    venue = cfg["train_venue"]
    variant = cfg["model_variant"]
    torch.set_num_threads(6)

    ck = torch.load(REPO / cfg["paths"]["runs"] / run_dir_name(cfg) / "best.pt",
                    map_location="cpu")
    model = build_model(ModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"]); model.eval()

    tr = load_split(cfg, "train", venue, mmap=False)
    va = load_split(cfg, "val", venue, mmap=False)
    ev = load_split(cfg, split, venue, mmap=False)

    tot, cnt = model_by_position(model, ev, max_batches=max_batches)
    mean = np.divide(tot, np.maximum(cnt, 1))
    ctrl = controls_by_position(tr, ev, va, float(cfg["controls"]["unigram_add_k"]))

    print(f"\nper-position NLL by context depth — {split} split, {venue}, "
          f"checkpoint step {ck['step']}")
    print(f"{'context depth':>16} {'n':>12} {'MODEL':>9} {'C1 uni':>9} {'C4 tri':>9}")
    for k, e in enumerate(EDGES):
        if cnt[k] == 0:
            continue
        hi = EDGES[k + 1] - 1 if k + 1 < len(EDGES) else "1023"
        cu = ctrl["C1_unigram"][0][k] / max(ctrl["C1_unigram"][1][k], 1)
        ct = ctrl["C4_trigram"][0][k] / max(ctrl["C4_trigram"][1][k], 1)
        print(f"{str(e)+'-'+str(hi):>16} {cnt[k]:>12,} {mean[k]:>9.4f} "
              f"{cu:>9.4f} {ct:>9.4f}")

    v = verdict(mean, cnt)
    print(f"\n  context gain (shallowest -> deepest bucket): "
          f"{v['context_gain_nats']:+.4f} nats")
    print(f"  {v['reading']}")
    cu_all = np.divide(ctrl["C1_unigram"][0], np.maximum(ctrl["C1_unigram"][1], 1))
    vu = verdict(cu_all, ctrl["C1_unigram"][1])
    print(f"  calibration — C1 unigram, which has NO context, gains "
          f"{vu['context_gain_nats']:+.4f} nats across the same buckets")

    out = {"split": split, "venue": venue, "checkpoint_step": int(ck["step"]),
           "edges": EDGES.tolist(), "counts": cnt.tolist(),
           "model_nll": mean.tolist(),
           "C1_nll": cu_all.tolist(),
           "C4_nll": np.divide(ctrl["C4_trigram"][0],
                               np.maximum(ctrl["C4_trigram"][1], 1)).tolist(),
           "verdict": v, "unigram_calibration": vu}
    p = REPO / cfg["paths"]["runs"] / f"position_nll_{split}_{venue}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"\n  -> {p.relative_to(REPO)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_fullepoch.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-batches", type=int, default=60)
    a = ap.parse_args()
    main(a.config, a.split, a.max_batches)
