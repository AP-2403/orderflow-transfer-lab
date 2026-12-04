"""results/figures/fig_learning_curve.pdf — the Week-3 deliverable curve.

One panel. The controls are drawn as horizontal reference lines rather than as
series, because they are constants the curve has to cross, not things that evolve —
and because the whole question the figure answers is "does validation NLL get below
the trigram line". Reference lines wear muted ink, not series colour.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import yaml                               # noqa: E402

from src.data.common import REPO                                   # noqa: E402
from src.figures.palette import INK, VENUE_COLORS                  # noqa: E402

TRAIN_C, VAL_C = VENUE_COLORS["binance"], VENUE_COLORS["okx"]      # slots 1 and 2

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.edgecolor": INK["muted"], "axes.linewidth": 0.6,
    "xtick.color": INK["secondary"], "ytick.color": INK["secondary"],
    "text.color": INK["primary"], "axes.labelcolor": INK["primary"],
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def main(cfg_path="configs/train_dev.yaml"):
    cfg = yaml.safe_load(open(REPO / cfg_path))
    variant = cfg["model_variant"]
    runs = REPO / cfg["paths"]["runs"]
    from src.train.train import run_dir_name
    hist = json.loads((runs / run_dir_name(cfg) / "history.json").read_text())
    # Reference lines must come from the SAME split as the plotted curve. The curve
    # is validation NLL, so the controls have to be the validation-split controls —
    # drawing test-split lines against a val curve would compare two populations.
    ctrl = json.loads((runs / f"controls_val_{cfg['train_venue']}.json").read_text())

    h = hist["history"]
    steps = np.array([r["step"] for r in h])
    tr = np.array([r["train_nll"] for r in h])
    va = np.array([r["val_nll"] for r in h])
    ev_per_step = cfg["optim"]["batch_sequences"] * (cfg["models"][variant]["ctx"] - 1)

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    fig.patch.set_facecolor("white")

    for y, lab, c in [(ctrl["uniform_reference"], "uniform over 16,384", INK["muted"]),
                      (ctrl["C1_unigram_train"], "C1 unigram", INK["muted"]),
                      (ctrl["C4_trigram_train"], "C4 trigram  (the bar)", INK["secondary"])]:
        ax.axhline(y, color=c, lw=1.0 if "trigram" in lab else 0.7,
                   ls=(0, (4, 2)) if "trigram" in lab else (0, (2, 2)), zorder=2)
        ax.text(steps.min() * 0.9, y, f"{lab}  {y:.3f}", fontsize=6.8,
                color=INK["secondary"], va="bottom", ha="left")

    ax.plot(steps, tr, color=TRAIN_C, lw=1.0, alpha=0.55, label="train (batch)", zorder=3)
    ax.plot(steps, va, color=VAL_C, lw=1.8, marker="o", ms=3.2,
            label="validation", zorder=4)

    best = va.min()
    bi = int(np.argmin(va))
    ax.plot([steps[bi]], [best], marker="o", ms=6, mfc="none", mec=VAL_C,
            mew=1.4, zorder=5)
    crossed = best < ctrl["C4_trigram_train"]
    ax.annotate(f"best val {best:.3f}" + ("  — below the bar" if crossed else "  — ABOVE the bar"),
                xy=(steps[bi], best), xytext=(0.30, 0.18), textcoords="axes fraction",
                fontsize=7.5, color=INK["primary"],
                arrowprops=dict(arrowstyle="-", lw=0.7, color=INK["muted"]))

    ax.set_xlabel(f"optimiser step   (x {ev_per_step:,} events per step)")
    ax.set_ylabel("NLL, nats per event")
    ax.set_title(f"S->S baseline, {cfg['train_venue']} -> {cfg['train_venue']}  "
                 f"({variant}, {hist['params']:,} params)",
                 loc="left", color=INK["primary"], pad=8)
    ax.grid(True, color=INK["grid"], linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.62, 0.55),
              labelcolor=INK["primary"])

    sec = ax.secondary_xaxis("top", functions=(lambda s: s * ev_per_step / 1e6,
                                               lambda m: m * 1e6 / ev_per_step))
    sec.set_xlabel("million training events seen", fontsize=7.5, color=INK["secondary"])
    sec.tick_params(labelsize=6.8, colors=INK["secondary"])

    fig.text(0.005, -0.06,
             f"Reference lines are the controls on the VALIDATION split — the same split "
             f"the curve is scored on, at identical positions. The run covers "
             f"{hist['epochs_equiv']:.2f} of one pass\nover the training split "
             f"({hist['elapsed_s']/60:.0f} min on 6 CPU cores): a gate check, not the "
             f"converged headline run PLAN.md budgets at <= 8 GPU-hours. The gate itself "
             f"is scored on test.",
             fontsize=6.5, color=INK["secondary"], ha="left", va="top")
    fig.tight_layout()

    out = REPO / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_learning_curve.{ext}", facecolor="white")
    print(f"wrote {out.relative_to(REPO)}/fig_learning_curve.pdf (+.png)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_dev.yaml")
    main(ap.parse_args().config)
