"""Controls C1, C2, C4 (METHODS.md §4), evaluated in nats per event.

C1  unigram fitted on the source TRAIN split, evaluated out-of-sample.
C2  unigram fitted on the EVALUATION split itself — oracle marginals. This is the
    entropy floor for any marginal-only explanation, and by construction no
    unigram can beat it. Used later for the entropy-normalised NLL of §5.1.
C4  trigram fitted on the source TRAIN split.

DEVIATION, deliberate. METHODS.md §4 says "backoff trigram". Stupid backoff is not
a normalised distribution, so it has no comparable NLL — the Week-3 gate is a
likelihood comparison, so the control has to be a proper density. C4 is therefore
an interpolated (Jelinek–Mercer) trigram,

    p(w | u,v) = [l3 a3 p3(w|u,v) + l2 a2 p2(w|v) + l1 p1(w)] / [l3 a3 + l2 a2 + l1]

with weights fitted on the VALIDATION split, and a3/a2 indicating whether each
context was observed in training. The renormalising denominator is not cosmetic:
without it the mixture is DEFICIENT wherever a context is unseen (it sums to
l2+l1, or to l1 alone), which inflates the control's NLL and would hand the model
an easier gate. See `_mix`. C4 is thereby a strictly stronger baseline than stupid
backoff, which is the conservative direction for a bar the model must clear.

All counts are held as sorted key arrays plus counts and looked up by binary
search, rather than dicts: 16384^2 possible bigram contexts do not fit in a dict
at this event count on 8 GB.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import yaml

from src.data.common import REPO
from src.train.pack import load_split

V = 16384


def valid_positions(starts: np.ndarray, n: int, order: int) -> np.ndarray:
    """Indices t such that a full n-gram ending at t lies inside one sequence.

    `order` is the number of history tokens required: 0 for unigram, 1 for bigram
    context, 2 for trigram context. N-grams never cross a sequence boundary.
    """
    ok = np.ones(n, dtype=bool)
    for s in starts[:-1]:
        ok[s:min(s + order, n)] = False
    return np.flatnonzero(ok)


def _unique_counts(keys: np.ndarray):
    k, c = np.unique(keys, return_counts=True)
    return k, c.astype(np.int64)


def _lookup(sorted_keys: np.ndarray, counts: np.ndarray, q: np.ndarray) -> np.ndarray:
    """counts[q] where present, else 0."""
    idx = np.searchsorted(sorted_keys, q)
    idx_c = np.clip(idx, 0, len(sorted_keys) - 1)
    hit = sorted_keys[idx_c] == q
    out = np.zeros(len(q), dtype=np.int64)
    out[hit] = counts[idx_c[hit]]
    return out


class Unigram:
    def __init__(self, tokens: np.ndarray, add_k: float = 1.0):
        self.counts = np.bincount(tokens.astype(np.int64), minlength=V).astype(np.float64)
        self.N = float(self.counts.sum())
        self.add_k = float(add_k)
        self.logp = np.log((self.counts + self.add_k) / (self.N + self.add_k * V))

    def nll(self, tokens: np.ndarray) -> float:
        return float(-self.logp[tokens.astype(np.int64)].mean())


class InterpolatedTrigram:
    def __init__(self, tokens: np.ndarray, starts: np.ndarray, add_k: float = 1.0):
        t = tokens.astype(np.int64)
        n = len(t)
        self.uni = Unigram(t, add_k)
        self.p1 = np.exp(self.uni.logp)

        p2 = valid_positions(starts, n, 1)          # (v -> w) at t: v=t-1, w=t
        k2 = t[p2 - 1] * V + t[p2]
        self.keys2, self.cnt2 = _unique_counts(k2)
        # context counts for the bigram: how often v appears as a left context
        self.ctx1 = np.bincount(t[p2 - 1], minlength=V).astype(np.int64)

        p3 = valid_positions(starts, n, 2)          # (u,v -> w)
        ctx = t[p3 - 2] * V + t[p3 - 1]
        k3 = ctx * V + t[p3]
        self.keys3, self.cnt3 = _unique_counts(k3)
        self.keysc, self.cntc = _unique_counts(ctx)  # counts of (u,v) as a context

        self.lam = np.array([1 / 3, 1 / 3, 1 / 3])   # (l3, l2, l1)

    def _components(self, tokens: np.ndarray, starts: np.ndarray):
        """(p3, p2, p1, avail3, avail2, pos) over the trigram-valid positions.

        `avail3` / `avail2` record whether the CONTEXT was observed in training —
        c(u,v) > 0 and c(v) > 0 respectively. They are not the same as "the n-gram
        was seen": p3 is a proper conditional over w whenever c(u,v) > 0, even if
        this particular w never followed. Mixing without them makes the model
        deficient (see `_mix`).
        """
        t = tokens.astype(np.int64)
        pos = valid_positions(starts, len(t), 2)
        u, v, w = t[pos - 2], t[pos - 1], t[pos]

        ctx = u * V + v
        cc = _lookup(self.keysc, self.cntc, ctx)
        c3 = _lookup(self.keys3, self.cnt3, ctx * V + w)
        p3 = np.where(cc > 0, c3 / np.maximum(cc, 1), 0.0)

        cv = self.ctx1[v]
        c2 = _lookup(self.keys2, self.cnt2, v * V + w)
        p2 = np.where(cv > 0, c2 / np.maximum(cv, 1), 0.0)

        return p3, p2, self.p1[w], cc > 0, cv > 0, pos

    @staticmethod
    def _mix(lam, p3, p2, p1, a3, a2):
        """Mixture renormalised by the weight of the AVAILABLE components.

        Plain Jelinek-Mercer with fixed weights is deficient: where the trigram
        context is unseen, sum_w p(w|u,v) = l2 + l1 < 1, and where the bigram
        context is unseen too it is only l1. Deficiency inflates NLL, which for a
        control the model has to beat is the wrong direction — it would hand the
        model an easier gate. Redistributing the missing weight over the available
        orders makes p sum to exactly 1 at every context.
        """
        num = lam[0] * p3 * a3 + lam[1] * p2 * a2 + lam[2] * p1
        den = lam[0] * a3 + lam[1] * a2 + lam[2]
        return num / den

    def fit_lambdas(self, tokens, starts):
        """Fit (l3, l2, l1) by direct NLL minimisation on the held-out split.

        EM is the usual estimator, but its M-step assumes every component is
        available at every position, which is exactly what `_mix` corrects. Direct
        optimisation over the 2-simplex is small (two free parameters), needs no
        such assumption, and optimises the objective actually reported.
        """
        from scipy.optimize import minimize
        p3, p2, p1, a3, a2, _ = self._components(tokens, starts)
        a3 = a3.astype(np.float64)
        a2 = a2.astype(np.float64)

        def obj(z):
            e = np.exp(z - z.max())
            lam = e / e.sum()
            p = self._mix(lam, p3, p2, p1, a3, a2)
            return float(-np.log(np.maximum(p, 1e-300)).mean())

        best, bz = None, None
        for z0 in ([0.0, 0.0, 0.0], [2.0, 0.0, -2.0], [-2.0, 2.0, 0.0]):
            r = minimize(obj, np.array(z0), method="Nelder-Mead",
                         options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000})
            if best is None or r.fun < best:
                best, bz = r.fun, r.x
        e = np.exp(bz - bz.max())
        self.lam = e / e.sum()
        return self.lam

    def nll(self, tokens: np.ndarray, starts: np.ndarray) -> float:
        p3, p2, p1, a3, a2, _ = self._components(tokens, starts)
        p = self._mix(self.lam, p3, p2, p1, a3.astype(float), a2.astype(float))
        return float(-np.log(np.maximum(p, 1e-300)).mean())

    def conditional(self, u: int, v: int) -> np.ndarray:
        """Full p(. | u, v) over the vocabulary.

        Exists so normalisation is directly checkable — the reason C4 is
        interpolated rather than stupid-backoff is that it must be a genuine
        density to appear in an NLL comparison. Also the entry point any future
        sampling would use. Exploits the key layout: trigram keys are
        ctx*V + w with ctx = u*V + v, so all w for a fixed context form one
        contiguous block in the sorted key array.
        """
        def _block(keys, cnts, base):
            lo = np.searchsorted(keys, base)
            hi = np.searchsorted(keys, base + V)
            out = np.zeros(V)
            if hi > lo:
                out[(keys[lo:hi] - base).astype(np.int64)] = cnts[lo:hi]
            return out

        ctx = u * V + v
        cc = _lookup(self.keysc, self.cntc, np.array([ctx]))[0]
        p3 = _block(self.keys3, self.cnt3, ctx * V) / cc if cc > 0 else np.zeros(V)
        cv = self.ctx1[v]
        p2 = _block(self.keys2, self.cnt2, v * V) / cv if cv > 0 else np.zeros(V)
        return self._mix(self.lam, p3, p2, self.p1, float(cc > 0), float(cv > 0))

    def coverage(self, tokens, starts):
        p3, p2, _, a3, a2, _ = self._components(tokens, starts)
        return {"trigram_ngram_hit_rate": float((p3 > 0).mean()),
                "bigram_ngram_hit_rate": float((p2 > 0).mean()),
                "trigram_context_seen": float(a3.mean()),
                "bigram_context_seen": float(a2.mean())}


def _aligned_targets(d):
    """Targets on trigram-valid positions, so all controls score the SAME events."""
    return valid_positions(d["starts"], len(d["token"]), 2)


def run(train_cfg="configs/train_dev.yaml", eval_split="test"):
    cfg = yaml.safe_load(open(REPO / train_cfg))
    venue = cfg["train_venue"]
    add_k = float(cfg["controls"]["unigram_add_k"])

    tr = load_split(cfg, "train", venue, mmap=False)
    va = load_split(cfg, "val", venue, mmap=False)
    ev = load_split(cfg, eval_split, venue, mmap=False)

    pos = _aligned_targets(ev)
    tgt = ev["token"][pos].astype(np.int64)
    print(f"[controls] eval split={eval_split} venue={venue}: "
          f"{len(ev['token']):,} events, {len(pos):,} scored "
          f"(trigram-valid positions; all controls and the model score these)")

    c1 = Unigram(tr["token"], add_k)
    nll_c1 = c1.nll(tgt)

    c2 = Unigram(ev["token"][pos], add_k)       # oracle marginals of the eval split
    nll_c2 = c2.nll(tgt)

    c4 = InterpolatedTrigram(tr["token"], tr["starts"], add_k)
    lam = c4.fit_lambdas(va["token"], va["starts"])
    nll_c4 = c4.nll(ev["token"], ev["starts"])
    cov = c4.coverage(ev["token"], ev["starts"])

    out = {
        "eval_split": eval_split, "venue": venue,
        "scored_events": int(len(pos)),
        "C1_unigram_train": nll_c1,
        "C2_unigram_oracle": nll_c2,
        "C4_trigram_train": nll_c4,
        "trigram_lambdas": {"l3_trigram": float(lam[0]), "l2_bigram": float(lam[1]),
                            "l1_unigram": float(lam[2])},
        "trigram_coverage": cov,
        "uniform_reference": float(np.log(V)),
    }
    d = REPO / cfg["paths"]["runs"]
    d.mkdir(parents=True, exist_ok=True)
    (d / f"controls_{eval_split}_{venue}.json").write_text(json.dumps(out, indent=1))

    print(f"\n  nats/event on {eval_split} ({venue})")
    print(f"    uniform over 16,384          {out['uniform_reference']:.4f}")
    print(f"    C1 unigram (fitted on train) {nll_c1:.4f}")
    print(f"    C2 unigram (ORACLE, on eval) {nll_c2:.4f}")
    print(f"    C4 trigram (fitted on train) {nll_c4:.4f}")
    print(f"\n    trigram lambdas  l3={lam[0]:.3f} l2={lam[1]:.3f} l1={lam[2]:.3f}")
    print(f"    coverage: trigram CONTEXT (u,v) seen {cov['trigram_context_seen']:.1%}, "
          f"full (u,v,w) seen {cov['trigram_ngram_hit_rate']:.1%}")
    print(f"              bigram  CONTEXT (v)   seen {cov['bigram_context_seen']:.1%}, "
          f"full (v,w) seen {cov['bigram_ngram_hit_rate']:.1%}")
    print(f"\n  >>> MODEL MUST BEAT: min(C1, C4) = {min(nll_c1, nll_c4):.4f} nats/event")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_dev.yaml")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    run(a.config, a.split)
