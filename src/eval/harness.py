"""The full evaluation stack (METHODS.md §5). One entry point, one JSON per run.

Likelihood side (§5.1)
    nats/event, aggregate. Per-FEATURE decomposition needs factorized heads and
    lands in Week 7; the composite head can only report one aggregate number, which
    is itself part of the argument (BRIEF.md §2 — the confounds were invisible
    precisely because only one number was available).

    ENTROPY-NORMALISED NLL = NLL(model) - NLL(C2 oracle unigram on the SAME split).
    This is the load-bearing metric, not a nicety. Raw NLL is not comparable across
    recalibrated tokenizers because refitting bin edges changes the marginal entropy
    of the token stream itself, so a model can look better or worse purely from how
    the target was carved up. Subtracting the split's own oracle-unigram entropy
    removes that term and leaves the conditional part, which is what C2 (dynamics
    transfer) is about. This is the direct answer to Cotterell et al. (2018), and
    every cross-venue and cross-condition number in Study A must carry it.

    Per-position bucketing delegates to src/eval/position.py rather than
    reimplementing the bucket edges.

Generation side (§5.2)
    KS and W1 against real held-out marginals for dt, volume, depth. Mean-variance
    normalised before W1, per the LOB-Bench convention, so the three quantities are
    commensurable.
    Tail-W1 on the top 1% of volume and dt, reported beside the IQR value — H5 is
    registered on the tail, and a tail metric is meaningless without the body
    beside it to show the improvement is not a uniform shift.
    Run-length distribution over consecutive identical composite tokens — H4.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import yaml
from scipy import stats

from src.data.common import REPO
from src.eval.controls import InterpolatedTrigram, Unigram, valid_positions, V
from src.eval.position import EDGES, controls_by_position, model_by_position
from src.model.transformer import ModelConfig, build_model
from src.train.pack import load_split
from src.train.train import Batcher, batch_nll, run_dir_name

RNG = np.random.default_rng(20260815)
MAXN = 500_000


def _samp(x, n=MAXN):
    x = np.asarray(x, dtype="float64")
    x = x[np.isfinite(x)]
    return x if x.size <= n else x[RNG.choice(x.size, n, replace=False)]


# ------------------------------------------------------------------ §5.1 likelihood
@torch.no_grad()
def likelihood_block(model, tr, va, ev, ctx, add_k=1.0, batch=16):
    pos = valid_positions(ev["starts"], len(ev["token"]), 2)
    tgt = ev["token"][pos].astype(np.int64)

    b = Batcher(ev, ctx, batch, seed=0, shuffle=False)
    tot, n = 0.0, 0
    for x, y, m in b.epoch():
        if not m.any():
            continue
        s, c = batch_nll(model, x, y, m)
        tot += float(s); n += c
    m_nll = tot / max(n, 1)
    assert n == len(pos), f"model scored {n}, controls {len(pos)}"

    c1 = Unigram(tr["token"], add_k).nll(tgt)
    c2 = Unigram(ev["token"][pos], add_k).nll(tgt)      # ORACLE on this split
    t = InterpolatedTrigram(tr["token"], tr["starts"], add_k)
    t.fit_lambdas(va["token"], va["starts"])
    c4 = t.nll(ev["token"], ev["starts"])

    # C3: source model on temporally shuffled target sequences. Marginals preserved
    # exactly, all temporal dependence destroyed, so NLL(C3) - NLL(model) is the
    # model's usable conditional signal. METHODS.md §4 calls this the sharpest control.
    sh = _shuffle_within_sequences(ev)
    bs = Batcher(sh, ctx, batch, seed=0, shuffle=False)
    tot_s, n_s = 0.0, 0
    for x, y, m in bs.epoch():
        if not m.any():
            continue
        s, c = batch_nll(model, x, y, m)
        tot_s += float(s); n_s += c
    c3 = tot_s / max(n_s, 1)

    return {
        "scored_events": int(n),
        "model_nll": m_nll,
        "C1_unigram_source": c1,
        "C2_unigram_oracle": c2,
        "C3_shuffled_target": c3,
        "C4_trigram_source": c4,
        # the metric that makes cross-tokenizer numbers comparable
        "entropy_normalised_nll": m_nll - c2,
        "entropy_normalised_C4": c4 - c2,
        "usable_conditional_signal": c3 - m_nll,
        "perplexity": float(np.exp(m_nll)),
    }


def _shuffle_within_sequences(d, seed=7):
    """Permute events inside each sequence; marginals exact, dynamics destroyed."""
    rng = np.random.default_rng(seed)
    tok = d["token"].copy()
    lvl = d["level"].copy()
    st = np.asarray(d["starts"])
    for a, b in zip(st[:-1], st[1:]):
        if b - a > 1:
            p = rng.permutation(b - a)
            tok[a:b] = tok[a:b][p]
            lvl[a:b] = lvl[a:b][p]
    return {**d, "token": tok, "level": lvl}


# ------------------------------------------------------------------ §5.2 generation
def _mv_norm(a, b):
    """Mean-variance normalise BOTH samples by the REAL sample's moments.

    LOB-Bench normalises so W1 is commensurable across quantities. Using the real
    sample's mean and sd for both is what preserves the comparison: normalising each
    by its own moments would divide out exactly the location and scale error the
    metric exists to detect.
    """
    mu, sd = float(np.mean(a)), float(np.std(a))
    sd = sd if sd > 0 else 1.0
    return (a - mu) / sd, (b - mu) / sd


def marginal_block(real: dict, gen: dict, tail_q=0.99):
    """KS, W1, and tail/IQR-split W1 for each marginal."""
    out = {}
    for k in real:
        if k not in gen:
            continue
        a, b = _samp(real[k]), _samp(gen[k])
        if a.size < 100 or b.size < 100:
            continue
        an, bn = _mv_norm(a, b)
        rec = {
            "ks": float(stats.ks_2samp(a, b).statistic),
            "w1_mvnorm": float(stats.wasserstein_distance(an, bn)),
            "n_real": int(a.size), "n_gen": int(b.size),
        }
        # tail vs body, split at the REAL distribution's quantile so both samples
        # are cut at the same physical threshold
        thr = float(np.quantile(a, tail_q))
        lo = float(np.quantile(a, 0.25)); hi = float(np.quantile(a, 0.75))
        at, bt = a[a >= thr], b[b >= thr]
        ai, bi = a[(a >= lo) & (a <= hi)], b[(b >= lo) & (b <= hi)]
        if at.size > 50 and bt.size > 50:
            atn, btn = _mv_norm(at, bt)
            rec["w1_tail_top1pct"] = float(stats.wasserstein_distance(atn, btn))
        if ai.size > 50 and bi.size > 50:
            ain, bin_ = _mv_norm(ai, bi)
            rec["w1_iqr"] = float(stats.wasserstein_distance(ain, bin_))
        rec["tail_threshold"] = thr
        out[k] = rec
    return out


def run_lengths(tokens: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Lengths of runs of consecutive identical composite tokens (H4 metric)."""
    st = np.asarray(starts)
    out = []
    for a, b in zip(st[:-1], st[1:]):
        seg = tokens[a:b]
        if len(seg) == 0:
            continue
        brk = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
        out.append(np.diff(np.r_[brk, len(seg)]))
    return np.concatenate(out) if out else np.array([], dtype=int)


def runlength_block(real_tok, real_st, gen_tok, gen_st):
    r = run_lengths(real_tok, real_st)
    g = run_lengths(gen_tok, gen_st)
    if r.size == 0 or g.size == 0:
        return {}
    return {
        "real_mean": float(r.mean()), "gen_mean": float(g.mean()),
        "real_p99": float(np.quantile(r, .99)), "gen_p99": float(np.quantile(g, .99)),
        "real_max": int(r.max()), "gen_max": int(g.max()),
        "real_repeat_rate": float((r > 1).sum() / r.size),
        "gen_repeat_rate": float((g > 1).sum() / g.size),
        "ks": float(stats.ks_2samp(r.astype(float), g.astype(float)).statistic),
        "w1": float(stats.wasserstein_distance(r.astype(float), g.astype(float))),
    }


# ------------------------------------------------------------------ position curves
def position_block(model, tr, va, ev, max_batches=None):
    """Model vs C1 vs C4 on identical context-depth buckets.

    The refinement that matters: absolute context gain is not the whole story. A
    trigram's gain SATURATES at depth 2 by construction — it cannot see further. So
    the diagnostic question is not only "does the model gain?" but "does it KEEP
    gaining past the bucket where C4 flattens?" A model that tracks C4 and flattens
    in the same bucket is using only local context, whatever its absolute NLL.
    """
    tot, cnt = model_by_position(model, ev, max_batches=max_batches)
    mean = np.divide(tot, np.maximum(cnt, 1))
    ctrl = controls_by_position(tr, ev, va)
    c1 = np.divide(ctrl["C1_unigram"][0], np.maximum(ctrl["C1_unigram"][1], 1))
    c4 = np.divide(ctrl["C4_trigram"][0], np.maximum(ctrl["C4_trigram"][1], 1))

    ok = np.flatnonzero(cnt > 0)
    first, last = ok[0], ok[-1]

    def _sat(curve):
        """First bucket after which the curve moves < 2% of its total range."""
        rng = curve[first] - curve[last]
        if rng <= 0:
            return int(first)
        for k in ok[:-1]:
            if abs(curve[k] - curve[last]) < 0.02 * rng:
                return int(k)
        return int(last)

    m_sat, c4_sat = _sat(mean), _sat(c4)
    gain_m = float(mean[first] - mean[last])
    gain_after = float(mean[c4_sat] - mean[last])   # model's gain past C4 saturation

    return {
        "edges": EDGES.tolist(), "counts": cnt.tolist(),
        "model_nll": mean.tolist(), "C1_nll": c1.tolist(), "C4_nll": c4.tolist(),
        "model_context_gain": gain_m,
        "C4_context_gain": float(c4[first] - c4[last]),
        "C1_context_gain": float(c1[first] - c1[last]),
        "model_saturation_bucket": m_sat,
        "C4_saturation_bucket": c4_sat,
        "model_gain_beyond_C4_saturation": gain_after,
        "reading": (
            "LOCAL-ONLY — model saturates at or before the trigram's depth; it is "
            "using only local context"
            if m_sat <= c4_sat and gain_after < 0.02 else
            "USES DEEP CONTEXT — model keeps gaining past the depth where the "
            "trigram saturates"),
    }


# ------------------------------------------------------------------ runner
def main(cfg_path, split="test", venue=None, gen_tokens=None, max_pos_batches=60):
    cfg = yaml.safe_load(open(REPO / cfg_path))
    venue = venue or cfg["train_venue"]
    torch.set_num_threads(6)

    ck = torch.load(REPO / cfg["paths"]["runs"] / run_dir_name(cfg) / "best.pt",
                    map_location="cpu")
    model = build_model(ModelConfig(**ck["cfg"])); model.load_state_dict(ck["model"])
    model.eval()

    tr = load_split(cfg, "train", venue, mmap=False)
    va = load_split(cfg, "val", venue, mmap=False)
    ev = load_split(cfg, split, venue, mmap=False)

    print(f"[harness] {split}/{venue}, checkpoint step {ck['step']}")
    lik = likelihood_block(model, tr, va, ev, ck["cfg"]["ctx"],
                           float(cfg["controls"]["unigram_add_k"]))
    print("  likelihood block done")
    posb = position_block(model, tr, va, ev, max_batches=max_pos_batches)
    print("  position block done")

    out = {"config": cfg_path, "split": split, "venue": venue,
           "checkpoint_step": int(ck["step"]),
           "likelihood": lik, "position": posb}

    if gen_tokens is not None:
        out["generation"] = "see harness.marginal_block / runlength_block"

    d = REPO / cfg["paths"]["runs"]
    p = d / f"harness_{split}_{venue}.json"
    p.write_text(json.dumps(out, indent=1))

    w = 32
    print(f"\n  {'model NLL':<{w}} {lik['model_nll']:8.4f} nats/event")
    print(f"  {'C1 unigram (source)':<{w}} {lik['C1_unigram_source']:8.4f}")
    print(f"  {'C2 unigram (oracle)':<{w}} {lik['C2_unigram_oracle']:8.4f}")
    print(f"  {'C3 shuffled target':<{w}} {lik['C3_shuffled_target']:8.4f}")
    print(f"  {'C4 trigram (source)':<{w}} {lik['C4_trigram_source']:8.4f}")
    print(f"\n  {'ENTROPY-NORMALISED model':<{w}} {lik['entropy_normalised_nll']:+8.4f}"
          f"   <- the cross-tokenizer-comparable number")
    print(f"  {'entropy-normalised C4':<{w}} {lik['entropy_normalised_C4']:+8.4f}")
    print(f"  {'usable conditional signal':<{w}} {lik['usable_conditional_signal']:+8.4f}"
          f"   (C3 - model; 0 => no conditional content)")
    print(f"\n  context gain: model {posb['model_context_gain']:+.4f}, "
          f"C4 {posb['C4_context_gain']:+.4f}, C1 {posb['C1_context_gain']:+.4f}")
    print(f"  saturation bucket: model {posb['model_saturation_bucket']}, "
          f"C4 {posb['C4_saturation_bucket']}")
    print(f"  model gain beyond C4 saturation: {posb['model_gain_beyond_C4_saturation']:+.4f}")
    print(f"  {posb['reading']}")
    print(f"\n  -> {p.relative_to(REPO)}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_fullepoch.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--venue", default=None)
    ap.add_argument("--max-pos-batches", type=int, default=60)
    a = ap.parse_args()
    main(a.config, a.split, a.venue, max_pos_batches=a.max_pos_batches)
