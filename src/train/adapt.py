"""Adaptation conditions A0-A4 (METHODS.md §3). The freeze logic lives ONLY here.

`src/README.md`: "adapt.py owns the trainable-parameter sets for A0-A4 in one place —
do not scatter freeze logic across the codebase, since the entire paper turns on
those definitions being exactly right."

| cond | tokenizer     | embeddings | body   | head   | trains? |
|------|---------------|------------|--------|--------|---------|
| A0   | source        | frozen     | frozen | frozen | no      |
| A1   | target-recal  | frozen     | frozen | frozen | no      |
| A2   | target-recal  | TRAINABLE  | frozen | TRAIN  | yes     |
| A3   | target-recal  | trainable  | train  | train  | yes     |
| A4   | target-recal  | from scratch (all trainable, no pretrained init)   | yes     |

Derived quantities (PLAN.md):
    delta_total = NLL(A0) - NLL(A4)
    delta_repr  = NLL(A0) - NLL(A2)
    rho_repr    = delta_repr / delta_total        -> H1, predicted > 0.5

LAYER-NORM AFFINE PARAMETERS — DECISION, settled 2026-08-15.
RMSNorm scale parameters are BODY, therefore FROZEN in A2. `interface` is exactly
the embedding tables, the tabular projection and the output head; everything else,
including every block's RMSNorm and the final `norm_f`, is body. The split is read
from `model.param_groups()` and is not re-derived here.

Rationale. A2 asks how much of the OOD gap representation adaptation alone can
recover, so "representation" must mean the input/output interface and nothing that
can rescale the body's internal computation. `norm_f` in particular feeds the head
for every token; letting A2 tune it would let the condition rescale the body's whole
output representation, which is the confound A2 exists to exclude. Lu et al. (2022)
finetune layer-norm affines and their §3.13 shows it matters — so freezing makes our
A2 strictly MORE conservative than theirs, biasing rho_repr DOWN, i.e. against H1's
registered direction. A deviation that works against our own prediction is the safe
one to take, and it is stated in the paper rather than buried.

`a2_train_layernorm: true` in the config flips it, for a robustness check. It is
false by default and the paper reports the frozen variant as primary.
"""
from __future__ import annotations

import copy
import json

import numpy as np
import torch

from src.model.transformer import ModelConfig, build_model

CONDITIONS = ("A0", "A1", "A2", "A3", "A4")


def tokenizer_for(cond: str) -> str:
    """Which token stream a condition reads. A0 alone uses the source edges."""
    return "tokens" if cond == "A0" else "tokens_recal"


def trains(cond: str) -> bool:
    return cond in ("A2", "A3", "A4")


def build_for_condition(cond: str, ck: dict | None, mcfg: ModelConfig,
                        a2_train_layernorm: bool = False):
    """Return (model, trainable_param_names). Frozen params get requires_grad=False."""
    if cond not in CONDITIONS:
        raise ValueError(f"unknown condition {cond}")

    model = build_model(mcfg)
    if cond == "A4":
        # from scratch: no pretrained init, everything trainable
        for p in model.parameters():
            p.requires_grad_(True)
        return model, [n for n, _ in model.named_parameters()]

    if ck is None:
        raise ValueError(f"{cond} requires a pretrained checkpoint")
    model.load_state_dict(ck["model"])

    groups = model.param_groups()
    named = dict(model.named_parameters())

    if cond in ("A0", "A1"):
        trainable = []
    elif cond == "A2":
        trainable = list(groups["interface"])
        if a2_train_layernorm:
            trainable += [n for n in groups["body"] if "norm" in n]
    else:                                    # A3, full finetune
        trainable = list(named)

    tset = set(trainable)
    for n, p in named.items():
        p.requires_grad_(n in tset)
    return model, trainable


def summarise(model, trainable: list[str]) -> dict:
    named = dict(model.named_parameters())
    tot = sum(p.numel() for p in named.values())
    tr = sum(named[n].numel() for n in trainable)
    g = model.param_groups()
    return {
        "params_total": int(tot),
        "params_trainable": int(tr),
        "trainable_fraction": float(tr / tot) if tot else 0.0,
        "interface_trainable": int(sum(named[n].numel()
                                       for n in g["interface"] if n in set(trainable))),
        "body_trainable": int(sum(named[n].numel()
                                  for n in g["body"] if n in set(trainable))),
        "layernorm_trainable": int(sum(named[n].numel() for n in trainable
                                       if "norm" in n)),
    }


def verify_freeze(model, cond: str, trainable: list[str]) -> None:
    """Assert the freeze actually took. A silent freeze failure would make A2 a
    full finetune and the whole decomposition meaningless, and it would not show up
    as an error anywhere else."""
    tset = set(trainable)
    for n, p in model.named_parameters():
        want = n in tset
        if p.requires_grad != want:
            raise AssertionError(
                f"{cond}: {n} requires_grad={p.requires_grad}, expected {want}")
    g = model.param_groups()
    if cond == "A2":
        body_on = [n for n in g["body"] if n in tset and "norm" not in n]
        if body_on:
            raise AssertionError(f"A2 has non-norm body params trainable: {body_on[:3]}")
        if not set(g["interface"]) <= tset:
            raise AssertionError("A2 must train the full interface")
    if cond in ("A0", "A1") and tset:
        raise AssertionError(f"{cond} must be fully frozen, got {len(tset)} trainable")


def grad_reaches_only(model, trainable: list[str], batch) -> dict:
    """Empirical check: run one backward pass and see which params got gradients.

    Stronger than inspecting requires_grad, because it catches the case where a
    parameter is frozen but its effect leaks through a path that still updates it
    (e.g. a tied weight, or an optimiser constructed over all parameters).
    """
    from src.train.train import batch_nll
    model.zero_grad(set_to_none=True)
    x, y, m = batch
    s, c = batch_nll(model, x, y, m)
    (s / max(c, 1)).backward()
    got = {n for n, p in model.named_parameters() if p.grad is not None
           and torch.any(p.grad != 0)}
    tset = set(trainable)
    return {"got_grad_but_frozen": sorted(got - tset)[:5],
            "n_got_grad": len(got), "n_trainable": len(tset),
            "clean": len(got - tset) == 0}


if __name__ == "__main__":
    import yaml
    from src.data.common import REPO
    from src.train.train import run_dir_name

    cfg = yaml.safe_load(open(REPO / "configs/train_fullepoch.yaml"))
    mc = dict(cfg["models"][cfg["model_variant"]])
    ck = torch.load(REPO / cfg["paths"]["runs"] / run_dir_name(cfg) / "best.pt",
                    map_location="cpu")
    print(f"{'cond':5} {'tokenizer':14} {'trains':7} {'trainable':>12} "
          f"{'frac':>7} {'iface':>11} {'body':>11} {'LN':>6}")
    for c in CONDITIONS:
        m, tr = build_for_condition(c, ck if c != "A4" else None, ModelConfig(**mc))
        verify_freeze(m, c, tr)
        s = summarise(m, tr)
        print(f"{c:5} {tokenizer_for(c):14} {str(trains(c)):7} "
              f"{s['params_trainable']:>12,} {s['trainable_fraction']:>7.1%} "
              f"{s['interface_trainable']:>11,} {s['body_trainable']:>11,} "
              f"{s['layernorm_trainable']:>6,}")
    print("\nall freeze assertions passed")
