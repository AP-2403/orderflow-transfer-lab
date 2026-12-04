"""Week-3 gate: model NLL against the controls, on identical scored positions.

The model is scored only where a trigram has full context (target offset >= 2 from
a sequence start), which is exactly the position set `controls.valid_positions(...,
order=2)` produces. Both sides are then measuring the same events and the
comparison means something.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch
import yaml

from src.data.common import REPO
from src.eval.controls import InterpolatedTrigram, Unigram, valid_positions
from src.model.transformer import ModelConfig, build_model
from src.train.pack import load_split
from src.train.train import Batcher, batch_nll, run_dir_name


@torch.no_grad()
def model_nll(model, d, ctx, batch=16):
    # Larger batch than training: no gradients to hold, and the chunked head keeps
    # the logit matrix bounded regardless of batch, so this is pure throughput.
    """Mean NLL in nats over the trigram-valid target positions."""
    b = Batcher(d, ctx, batch, seed=0, shuffle=False)
    tot, n = 0.0, 0
    for i, (x, y, m) in enumerate(b.epoch()):
        if not m.any():
            continue
        s, c = batch_nll(model, x, y, m)
        tot += float(s); n += c
        if i % 25 == 0:
            print(f"    ...{i}/{len(b)} batches, {n:,} targets", flush=True)
    return tot / max(n, 1), n


def consumed_subset(tr, ctx, batch, seed, steps):
    """Rebuild exactly the training events the model actually consumed.

    The Batcher walks a seeded permutation of sequences, so replaying it with the
    same seed recovers the consumed set. Needed because a CPU-budgeted run stops
    well short of one epoch while C1/C4 are fitted on the whole training split —
    without this, a miss cannot be attributed between "the model is worse than a
    trigram" and "the model saw a fraction of the trigram's data".
    """
    b = Batcher(tr, ctx, batch, seed=seed)
    n_seq = len(b.idx)
    one_epoch_steps = math.ceil(n_seq / batch)
    if steps > one_epoch_steps:
        raise ValueError(
            f"run covered {steps} steps but one epoch is {one_epoch_steps}: a single "
            "permutation no longer reconstructs the consumed set. Replay epoch by epoch.")
    # Within one epoch the Batcher walks ONE permutation and the final batch is
    # partial, so steps*batch can exceed n_seq by up to batch-1 without the run
    # having wrapped. Clamp rather than reject: at exactly one epoch the consumed
    # set is the whole split, and the data-matched control degenerates to the full
    # control — which is the intended state for this run, not an error.
    draws = min(steps * batch, n_seq)
    rows = b.rng.permutation(n_seq)[:draws]
    sel = b.idx[rows]
    order = np.argsort(sel[:, 0])
    sel = sel[order]
    toks, starts, n = [], [], 0
    for s, ln in sel:
        toks.append(tr["token"][int(s):int(s) + int(ln)])
        starts.append(n)
        n += int(ln)
    starts.append(n)
    return {"token": np.concatenate(toks), "starts": np.asarray(starts, dtype=np.int64)}


def main(cfg_path="configs/train_dev.yaml", split="test"):
    cfg = yaml.safe_load(open(REPO / cfg_path))
    venue = cfg["train_venue"]
    variant = cfg["model_variant"]
    torch.set_num_threads(6)

    ck_path = REPO / cfg["paths"]["runs"] / run_dir_name(cfg) / "best.pt"
    ck = torch.load(ck_path, map_location="cpu")
    model = build_model(ModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"[eval] checkpoint step {ck['step']}, val_nll {ck['val_nll']:.4f}")

    tr = load_split(cfg, "train", venue, mmap=False)
    va = load_split(cfg, "val", venue, mmap=False)
    ev = load_split(cfg, split, venue, mmap=False)

    pos = valid_positions(ev["starts"], len(ev["token"]), 2)
    tgt = ev["token"][pos].astype(np.int64)

    print(f"[eval] scoring model on {split} ({venue})...")
    m_nll, m_n = model_nll(model, ev, ck["cfg"]["ctx"])
    assert m_n == len(pos), f"model scored {m_n} targets, controls score {len(pos)}"

    add_k = float(cfg["controls"]["unigram_add_k"])
    c1 = Unigram(tr["token"], add_k).nll(tgt)
    c2 = Unigram(ev["token"][pos], add_k).nll(tgt)
    c4m = InterpolatedTrigram(tr["token"], tr["starts"], add_k)
    c4m.fit_lambdas(va["token"], va["starts"])
    c4 = c4m.nll(ev["token"], ev["starts"])

    # Data-matched controls: same statistics, fitted only on what the model saw.
    # Keyed on the CHECKPOINT's step, not the run's final step — best.pt can predate
    # the end of training, and the matched control must describe the data behind the
    # weights actually being scored.
    sub = consumed_subset(tr, ck["cfg"]["ctx"], cfg["optim"]["batch_sequences"],
                          cfg["optim"]["seed"], int(ck["step"]))
    frac = len(sub["token"]) / len(tr["token"])
    c1_m = Unigram(sub["token"], add_k).nll(tgt)
    c4_mm = InterpolatedTrigram(sub["token"], sub["starts"], add_k)
    c4_mm.fit_lambdas(va["token"], va["starts"])
    c4_m = c4_mm.nll(ev["token"], ev["starts"])

    bar = min(c1, c4)
    passed = m_nll < bar
    out = {
        "split": split, "venue": venue, "variant": variant,
        "checkpoint_step": int(ck["step"]), "scored_events": int(m_n),
        "model_nll": m_nll, "C1_unigram_train": c1, "C2_unigram_oracle": c2,
        "C4_trigram_train": c4, "uniform": float(np.log(16384)),
        "model_train_events_seen": int(len(sub["token"])),
        "model_epoch_fraction": float(frac),
        "C1_unigram_data_matched": c1_m,
        "C4_trigram_data_matched": c4_m,
        "GATE_PASSED_data_matched": bool(m_nll < min(c1_m, c4_m)),
        "bar_min_C1_C4": bar,
        "gap_vs_trigram_nats": c4 - m_nll,
        "gap_vs_trigram_pct": 100 * (c4 - m_nll) / c4,
        "gap_vs_unigram_nats": c1 - m_nll,
        "entropy_normalised_nll": m_nll - c2,
        "perplexity_model": float(np.exp(m_nll)),
        "perplexity_trigram": float(np.exp(c4)),
        "GATE_PASSED": bool(passed),
    }
    d = REPO / cfg["paths"]["runs"]
    (d / f"gate_week3_{split}_{venue}.json").write_text(json.dumps(out, indent=1))

    w = 34
    print("\n" + "=" * 74)
    print("WEEK-3 HARD GATE".center(74))
    print("=" * 74)
    print(f"  {split} split, {venue}, {m_n:,} scored events (identical for all rows)\n")
    print(f"  {'uniform over 16,384':<{w}} {np.log(16384):8.4f} nats/event")
    print(f"  {'C1  unigram (train)':<{w}} {c1:8.4f}")
    print(f"  {'C2  unigram (ORACLE, eval split)':<{w}} {c2:8.4f}")
    print(f"  {'C4  trigram (train)':<{w}} {c4:8.4f}")
    print(f"  {'MODEL  ' + variant:<{w}} {m_nll:8.4f}")
    print(f"\n  -- data-matched controls: refit on ONLY the {frac:.1%} of the training")
    print(f"     split the model actually consumed ({len(sub['token']):,} events) --")
    print(f"  {'C1  unigram (matched data)':<{w}} {c1_m:8.4f}")
    print(f"  {'C4  trigram (matched data)':<{w}} {c4_m:8.4f}")
    print(f"  {'matched bar':<{w}} {min(c1_m, c4_m):8.4f}   "
          f"model {'BEATS' if m_nll < min(c1_m, c4_m) else 'does NOT beat'} it")

    print(f"\n  bar = min(C1, C4)                  {bar:8.4f}")
    print(f"  model - bar                        {m_nll - bar:+8.4f} nats")
    print(f"  gap vs trigram                     {out['gap_vs_trigram_nats']:+8.4f} nats "
          f"({out['gap_vs_trigram_pct']:+.1f}%)")
    print(f"  gap vs unigram                     {out['gap_vs_unigram_nats']:+8.4f} nats")
    print(f"  entropy-normalised (model - C2)    {out['entropy_normalised_nll']:+8.4f} nats")
    print(f"  perplexity: model {out['perplexity_model']:,.1f} vs trigram "
          f"{out['perplexity_trigram']:,.1f}")
    print(f"\n  >>> GATE {'PASSED' if passed else 'FAILED'} <<<")
    if not passed:
        print("  PLAN.md Week 3: stop and debug. Do not proceed to Week 4, and do not")
        print("  tune hyperparameters to make this pass.")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_dev.yaml")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    main(a.config, a.split)
