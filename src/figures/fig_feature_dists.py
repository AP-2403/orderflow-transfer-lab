"""results/figures/fig_feature_dists.pdf — reproduction of TradeFM Figure 1.

TradeFM Fig. 1 claims three shapes, conditioned on liquidity: "Price features are
leptokurtic (Laplace); volume follows a heavy-tailed power-law; and interarrival
time is exponential."

Each panel is drawn in the coordinate system where the CLAIMED shape is a straight
line — Laplace on semi-log-y, power law on log-log survival, exponential on
semi-log-y survival. A density plot can look vaguely right for many shapes; a
straight-line diagnostic can be falsified by eye, which is the point of running
this as a gate item rather than decoration.

Liquidity tier is an ordered variable, so it takes a validated one-hue ordinal ramp
(src/figures/palette.py), not categorical hues.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

from src.data.common import REPO, assets, date_range, load_config, path, tier_of  # noqa: E402
from src.figures.palette import INK, TIER_ORDER, TIER_RAMP, VENUE_COLORS          # noqa: E402

RNG = np.random.default_rng(20260814)
MAXN = 600_000

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
    "axes.edgecolor": INK["muted"], "axes.linewidth": 0.6,
    "xtick.color": INK["secondary"], "ytick.color": INK["secondary"],
    "text.color": INK["primary"], "axes.labelcolor": INK["primary"],
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK["primary"], loc="left", pad=6)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, color=INK["grid"], linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _sample(x, n=MAXN):
    x = np.asarray(x, dtype="float64")
    x = x[np.isfinite(x)]
    return x if x.size <= n else x[RNG.choice(x.size, n, replace=False)]


def load_by_tier(cfg, venue, cols):
    tiers = tier_of(cfg)
    out = {t: {c: [] for c in cols} for t in TIER_ORDER}
    for asset in assets(cfg):
        for day in date_range(cfg):
            f = path(cfg, "processed", "features", venue, asset, f"{day.isoformat()}.parquet")
            if not f.exists():
                continue
            df = pd.read_parquet(f, columns=cols)
            for c in cols:
                out[tiers[asset]][c].append(df[c].to_numpy())
    return {t: {c: (np.concatenate(v) if v else np.array([])) for c, v in d.items()}
            for t, d in out.items()}


def survival(x, log_x=False, npts=220):
    x = np.sort(x[x > 0]) if log_x else np.sort(x)
    if x.size == 0:
        return np.array([]), np.array([])
    q = (np.geomspace(1, x.size, npts) if log_x
         else np.linspace(1, x.size, npts)).astype(int) - 1
    q = np.unique(np.clip(q, 0, x.size - 1))
    return x[q], 1.0 - q / x.size


def density(x, lo, hi, bins=160):
    x = x[(x >= lo) & (x <= hi)]
    h, e = np.histogram(x, bins=bins, range=(lo, hi), density=True)
    return 0.5 * (e[1:] + e[:-1]), h


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    src = cfg["source_venue"]
    data = load_by_tier(cfg, src, ["dp", "level", "notional", "dt"])

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.patch.set_facecolor("white")

    # -- A: price depth, semi-log-y density. Laplace => two straight arms --------
    ax = axes[0, 0]
    for t in TIER_ORDER:
        x = _sample(data[t]["dp"]) * 1e4                    # -> bps
        if x.size == 0:
            continue
        lo, hi = np.percentile(x, [0.5, 99.5])
        c, h = density(x, lo, hi)
        m = h > 0
        ax.plot(c[m], h[m], color=TIER_RAMP[t], lw=1.4, label=t, zorder=3)
    ax.set_yscale("log")
    _style(ax, "A  Price depth $\\delta p$", "depth (bps)", "density")
    ax.legend(title="liquidity tier", frameon=False, title_fontsize=7,
              labelcolor=INK["primary"])

    # -- B: relative price level, semi-log-y density -----------------------------
    ax = axes[0, 1]
    for t in TIER_ORDER:
        x = _sample(data[t]["level"]) * 1e4
        if x.size == 0:
            continue
        lo, hi = np.percentile(x, [0.5, 99.5])
        c, h = density(x, lo, hi)
        m = h > 0
        ax.plot(c[m], h[m], color=TIER_RAMP[t], lw=1.4, label=t, zorder=3)
    ax.set_yscale("log")
    _style(ax, "B  Price level vs UTC open $\\Delta p$", "level (bps)", "density")

    # -- C: size, log-log survival. Power law => straight line -------------------
    ax = axes[1, 0]
    for t in TIER_ORDER:
        x, s = survival(_sample(data[t]["notional"]), log_x=True)
        if x.size == 0:
            continue
        ax.plot(x, s, color=TIER_RAMP[t], lw=1.4, label=t, zorder=3)
    # Reference: a true power law is a straight line here. Slope from the pooled
    # Hill estimate on the top 1% (the same statistic gate check G1b reports).
    pooled = _sample(np.concatenate([data[t]["notional"] for t in TIER_ORDER]))
    pooled = np.sort(pooled[pooled > 0])
    tail = pooled[int(0.99 * pooled.size):]
    alpha = 1.0 / np.mean(np.log(tail / tail.min()))
    xr = np.geomspace(tail.min(), pooled.max(), 50)
    ax.plot(xr, 0.01 * (xr / tail.min()) ** (-alpha), ls=(0, (4, 2)), lw=0.9,
            color=INK["muted"], zorder=2,
            label=f"power law, $\\alpha$={alpha:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(1e-6, 1.5)
    _style(ax, "C  Trade size (quote notional)", "notional (USDT)", "P(X > x)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[-1:], l[-1:], frameon=False, loc="lower left", labelcolor=INK["primary"])

    # -- D: interarrival, SEMI-log-y survival, rescaled by the tier mean.
    # Exponential => straight line. Log-log would be the wrong coordinate: an
    # exponential curves there regardless, so the claim could not be falsified.
    # Rescaling by the mean puts all three tiers on one axis and makes the
    # reference exp(-x) common to all of them.
    ax = axes[1, 1]
    for t in TIER_ORDER:
        x = _sample(data[t]["dt"])
        x = x[x > 0]
        if x.size == 0:
            continue
        xs, s = survival(x / x.mean())
        ax.plot(xs, s, color=TIER_RAMP[t], lw=1.4, label=t, zorder=3)
    xr = np.linspace(0, 8, 50)
    ax.plot(xr, np.exp(-xr), ls=(0, (4, 2)), lw=0.9, color=INK["muted"], zorder=2,
            label="exponential")
    ax.set_yscale("log"); ax.set_xlim(0, 8); ax.set_ylim(1e-5, 1.5)
    _style(ax, "D  Interarrival time $\\Delta t$", "$\\Delta t$ / mean", "P(X > x)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[-1:], l[-1:], frameon=False, loc="upper right", labelcolor=INK["primary"])

    fig.suptitle("Order-event feature distributions by liquidity tier "
                 f"({src}, {cfg['dates']['start']} to {cfg['dates']['end']})",
                 fontsize=9.5, x=0.005, ha="left", color=INK["primary"])
    fig.text(0.005, -0.035,
             "Reproduction of TradeFM Fig. 1 on crypto order events. Each panel is drawn in the "
             "coordinates where the claimed shape is a straight line: Laplace on semi-log-y (A, B),\n"
             "power law on log-log survival (C), exponential on semi-log survival rescaled by the tier "
             "mean (D). Dashed grey is the claimed reference shape.\nSize is quote notional, not base "
             "units. Interarrivals sit above the exponential in every tier (CV 1.9-2.2, not 1): "
             "over-dispersed, not exponential.",
             fontsize=6.5, color=INK["secondary"], ha="left", va="top")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out = REPO / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_feature_dists.{ext}", facecolor="white")
    print(f"wrote {out.relative_to(REPO)}/fig_feature_dists.pdf (+.png)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    main(ap.parse_args().config)
