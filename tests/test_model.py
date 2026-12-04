"""Correctness tests for the model and the controls.

Causality is the one that matters most: a leak would make the Week-3 gate pass for
the wrong reason, and it is invisible in a loss curve.

Run: .venv311/bin/python -m tests.test_model
"""
from __future__ import annotations

import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from src.model.transformer import ModelConfig, build_model, apply_rope, build_rope  # noqa: E402
from src.eval.controls import InterpolatedTrigram, Unigram, valid_positions, V      # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


SMALL = ModelConfig(n_layer=2, d_model=64, d_ff=128, n_head=4, n_kv_head=2,
                    ctx=32, d_emb_trade=32, d_emb_ctx=8)


def test_shapes_and_params():
    print("model construction")
    m = build_model(SMALL)
    B, T = 3, 16
    tok = torch.randint(0, V, (B, T)); liq = torch.randint(0, 3, (B, T))
    ven = torch.randint(0, 2, (B, T)); lvl = torch.randint(0, 32, (B, T))
    out = m(tok, liq, ven, lvl)
    check("output shape (B,T,vocab)", tuple(out.shape) == (B, T, V), str(out.shape))
    h = m.forward_hidden(tok, liq, ven, lvl)
    check("forward_hidden matches forward", torch.allclose(m.head(h), out, atol=1e-5))
    check("GQA divisibility enforced", SMALL.n_head % SMALL.n_kv_head == 0)

    g = m.param_groups()
    names = set(dict(m.named_parameters()))
    check("param groups partition all parameters",
          set(g["interface"]) | set(g["body"]) == names
          and not (set(g["interface"]) & set(g["body"])))
    check("embeddings+head are interface",
          all(n.startswith(("embed.", "head.")) for n in g["interface"]))
    check("RMSNorm affines are body (documented choice)",
          all("norm" not in n for n in g["interface"])
          and any(n.endswith("norm.weight") or n.startswith("norm_f") for n in g["body"]))
    check("norm_f grouped as body", any(n.startswith("norm_f") for n in g["body"]))


def test_causality():
    print("causality — the leak test")
    torch.manual_seed(0)
    m = build_model(SMALL).eval()
    B, T = 1, 12
    tok = torch.randint(0, V, (B, T)); liq = torch.zeros(B, T, dtype=torch.long)
    ven = torch.zeros(B, T, dtype=torch.long); lvl = torch.zeros(B, T, dtype=torch.long)
    with torch.no_grad():
        base = m(tok, liq, ven, lvl)

    # Perturbing position k must not move outputs at positions < k.
    k = 7
    tok2 = tok.clone(); tok2[0, k] = (tok2[0, k] + 5077) % V
    with torch.no_grad():
        pert = m(tok2, liq, ven, lvl)
    check("future token does not affect earlier outputs",
          torch.allclose(base[:, :k], pert[:, :k], atol=1e-6),
          f"max delta {float((base[:, :k]-pert[:, :k]).abs().max()):.2e}")
    check("perturbation does affect its own position",
          not torch.allclose(base[:, k], pert[:, k], atol=1e-6))

    # Same for a contextual field.
    lvl2 = lvl.clone(); lvl2[0, k] = 17
    with torch.no_grad():
        pert2 = m(tok, liq, ven, lvl2)
    check("future context feature does not affect earlier outputs",
          torch.allclose(base[:, :k], pert2[:, :k], atol=1e-6))

    # Truncation equivalence: prefix-only input reproduces prefix outputs.
    with torch.no_grad():
        trunc = m(tok[:, :k], liq[:, :k], ven[:, :k], lvl[:, :k])
    check("prefix run reproduces prefix outputs",
          torch.allclose(base[:, :k], trunc, atol=1e-5),
          f"max delta {float((base[:, :k]-trunc).abs().max()):.2e}")


def test_rope():
    print("RoPE")
    cos, sin = build_rope(8, 16, 10000.0)
    x = torch.randn(1, 1, 16, 8)
    y = apply_rope(x, cos, sin)
    check("rope preserves norm per position",
          torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5))
    check("rope is identity at position 0",
          torch.allclose(x[0, 0, 0], y[0, 0, 0], atol=1e-6))
    # relative-position property: dot product depends only on the offset
    q = torch.randn(1, 1, 16, 8); k = torch.randn(1, 1, 16, 8)
    qr, kr = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    d1 = (qr[0, 0, 5] * kr[0, 0, 3]).sum()
    q2 = torch.roll(q, 4, dims=2); k2 = torch.roll(k, 4, dims=2)
    qr2, kr2 = apply_rope(q2, cos, sin), apply_rope(k2, cos, sin)
    d2 = (qr2[0, 0, 9] * kr2[0, 0, 7]).sum()
    check("rope dot product depends only on relative offset",
          torch.allclose(d1, d2, atol=1e-4), f"{float(d1):.5f} vs {float(d2):.5f}")


def test_untrained_nll():
    print("untrained model is near uniform")
    torch.manual_seed(0)
    m = build_model(SMALL).eval()
    B, T = 4, 24
    tok = torch.randint(0, V, (B, T))
    z = torch.zeros(B, T, dtype=torch.long)
    with torch.no_grad():
        lo = m(tok, z, z, z)
        nll = torch.nn.functional.cross_entropy(lo[:, :-1].reshape(-1, V),
                                                tok[:, 1:].reshape(-1)).item()
    check("initial NLL within 0.3 nats of log(16384)=9.704",
          abs(nll - np.log(V)) < 0.3, f"got {nll:.3f}")


def test_controls():
    print("controls")
    rng = np.random.default_rng(0)
    n = 40000
    toks = rng.integers(0, 50, n).astype(np.int16)
    starts = np.array([0, 10000, 25000, n], dtype=np.int64)

    pos = valid_positions(starts, n, 2)
    check("valid_positions excludes 2 events after each sequence start",
          len(pos) == n - 2 * (len(starts) - 1))
    check("no valid position is within 2 of a start",
          all(not any(s <= p < s + 2 for s in starts[:-1]) for p in pos[:200]))

    u = Unigram(toks, add_k=1.0)
    check("unigram is a normalised distribution", abs(np.exp(u.logp).sum() - 1.0) < 1e-9)
    # add-k spreads mass over all V=16384 slots, not just the 50 observed, so the
    # NLL sits above log(50) by exactly the smoothing cost. Check that value, not log(50).
    expected = -np.log((40000 / 50 + 1.0) / (40000 + 1.0 * V))
    check("unigram NLL matches add-k prediction",
          abs(u.nll(toks.astype(np.int64)) - expected) < 0.02,
          f"got {u.nll(toks.astype(np.int64)):.4f} expected {expected:.4f}")
    u0 = Unigram(toks, add_k=1e-9)
    check("unsmoothed unigram NLL is log(50) for uniform data",
          abs(u0.nll(toks.astype(np.int64)) - np.log(50)) < 0.02,
          f"got {u0.nll(toks.astype(np.int64)):.4f}")

    # A deterministic bigram chain must be learned nearly perfectly.
    seq = np.zeros(30000, dtype=np.int16)
    for i in range(1, len(seq)):
        seq[i] = (seq[i - 1] * 7 + 1) % 50
    st = np.array([0, len(seq)], dtype=np.int64)
    t = InterpolatedTrigram(seq, st, add_k=1e-6)
    t.fit_lambdas(seq, st)
    nll = t.nll(seq, st)
    check("trigram learns a deterministic chain (NLL ~ 0)", nll < 0.05, f"got {nll:.4f}")
    check("lambdas sum to 1", abs(t.lam.sum() - 1.0) < 1e-9)
    check("lambdas are non-negative", bool((t.lam >= 0).all()))

    # Interpolated model must be a proper density: p(.|u,v) sums to 1 over the vocab.
    # This is the property stupid backoff lacks and the reason C4 is interpolated.
    for (cu, cv) in [(int(seq[10]), int(seq[11])), (int(seq[100]), int(seq[101])),
                     (V - 1, V - 2)]:                      # last pair: unseen context
        tot = float(t.conditional(cu, cv).sum())
        check(f"conditional normalises at context ({cu},{cv})",
              abs(tot - 1.0) < 1e-9, f"sums to {tot:.9f}")
    check("conditional is non-negative", bool((t.conditional(int(seq[10]), int(seq[11])) >= 0).all()))
    # conditional() must agree with the per-position path used for NLL
    st2 = np.array([0, 3], dtype=np.int64)
    trip = np.array([seq[10], seq[11], seq[12]], dtype=np.int16)
    p3q, p2q, p1q, a3q, a2q, _ = t._components(trip, st2)
    direct = float(t._mix(t.lam, p3q, p2q, p1q,
                          a3q.astype(float), a2q.astype(float))[0])
    check("conditional agrees with the scoring path",
          abs(direct - t.conditional(int(seq[10]), int(seq[11]))[int(seq[12])]) < 1e-12)


def test_gate_alignment():
    """The model and the controls must score the IDENTICAL target multiset.

    If they diverge the Week-3 gate compares two different things and any verdict
    it produces is meaningless. Degenerate sequences (length 1, 2, 3) are included
    because that is where the two code paths — a per-sequence length filter in the
    Batcher, a per-position mask in valid_positions — could disagree.
    """
    print("gate alignment: model vs controls score the same targets")
    from src.train.train import Batcher
    rng = np.random.default_rng(0)
    lens = [1, 2, 3, 4, 17, 1024, 999, 5, 2, 1, 600]
    starts = np.cumsum([0] + lens).astype(np.int64)
    n = int(starts[-1])
    d = {"token": rng.integers(0, V, n).astype(np.int16),
         "liq": np.zeros(n, dtype=np.int8), "venue": np.zeros(n, dtype=np.int8),
         "level": rng.integers(0, 32, n).astype(np.int8),
         "seq": np.zeros(n, dtype=np.int32), "starts": starts}
    ctrl_pos = valid_positions(starts, n, 2)
    b = Batcher(d, 1024, 3, seed=0, shuffle=False)
    tot, tgts = 0, []
    for x, y, m in b.epoch():
        tot += int(m.sum())
        tgts.append(y[m].numpy())
    check("scored-target counts match", len(ctrl_pos) == tot,
          f"controls {len(ctrl_pos)} vs model {tot}")
    check("scored-target multisets match",
          np.array_equal(np.sort(np.concatenate(tgts)),
                         np.sort(d["token"][ctrl_pos].astype(np.int64))))


if __name__ == "__main__":
    for fn in [test_shapes_and_params, test_causality, test_rope,
               test_untrained_nll, test_controls, test_gate_alignment]:
        fn()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILURES: {FAILS}")
        sys.exit(1)
    print("all model tests passed")
