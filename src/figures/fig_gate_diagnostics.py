"""results/figures/fig_gate_diagnostics.pdf — the plotted half of the Week-2 gate.

Three panels:
  A  cross-venue agreement of the scale-invariant depth feature (gate G4)
  B  events per date-asset pair by venue — the TradeFM Table 6 analogue, and the
     raw material for H3 (gate G5's "recorded and plotted")
  C  reserved out-of-range bin mass by feature and venue (BRIEF.md §2(a)),
     event-weighted against equal-asset-weighted so the venue effect is separated
     from the asset-mix effect

Venue is an unordered pair, so it takes categorical slots 1-2 (validated in
src/figures/palette.py). Panel C uses the same two hues for the two venues and
distinguishes the two weightings by fill vs hatch, not by a third hue.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

from src.data.common import REPO, assets, date_range, load_config, path   # noqa: E402
from src.data.tokenize import outlier_report                              # noqa: E402
from src.figures.palette import INK, VENUE_COLORS                         # noqa: E402

RNG = np.random.default_rng(20260814)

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


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    s, t = cfg["source_venue"], cfg["target_venue"]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.3))
    fig.patch.set_facecolor("white")

    # -- A: cross-venue depth, same asset ---------------------------------------
    ax = axes[0]
    asset = assets(cfg)[0]
    for v in (s, t):
        xs = []
        for day in date_range(cfg):
            f = path(cfg, "processed", "features", v, asset, f"{day.isoformat()}.parquet")
            if f.exists():
                xs.append(pd.read_parquet(f, columns=["dp"])["dp"].to_numpy())
        x = np.concatenate(xs) * 1e4
        if x.size > 400_000:
            x = x[RNG.choice(x.size, 400_000, replace=False)]
        lo, hi = np.percentile(x, [0.5, 99.5])
        h, e = np.histogram(x, bins=140, range=(lo, hi), density=True)
        c = 0.5 * (e[1:] + e[:-1])
        m = h > 0
        ax.plot(c[m], h[m], color=VENUE_COLORS[v], lw=1.4, label=v, zorder=3)
    ax.set_yscale("log")
    _style(ax, f"A  Same asset, two venues — depth ({asset})", "depth (bps)", "density")
    ax.legend(frameon=False, labelcolor=INK["primary"])

    # -- B: events per date-asset pair -------------------------------------------
    ax = axes[1]
    meta = pd.read_parquet(path(cfg, "processed", "sequences", "sequences_meta.parquet"))
    pair = meta.groupby(["venue", "asset", "date"])["day_events"].first().reset_index()
    meds = {}
    for v in (s, t):
        x = np.sort(pair.loc[pair.venue == v, "day_events"].to_numpy())
        meds[v] = float(np.median(x))
        ax.plot(x, np.linspace(0, 1, x.size), color=VENUE_COLORS[v], lw=1.4,
                label=f"{v} (median {meds[v]:,.0f})", zorder=3)
        ax.axvline(meds[v], color=VENUE_COLORS[v], lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.set_xscale("log")
    _style(ax, "B  Events per date-asset pair", "order events (log)", "cumulative share")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK["primary"])
    ax.text(0.98, 0.04,
            f"spread across venues {max(meds.values())/min(meds.values()):.1f}x\n"
            f"across all pairs {pair.day_events.max()/max(pair.day_events.min(),1):,.0f}x",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.8, color=INK["secondary"])

    # -- C: reserved outlier-bin mass ---------------------------------------------
    ax = axes[2]
    _, piv = outlier_report(cfg)
    feats = list(piv["feature"])
    xpos = np.arange(len(feats))
    w = 0.2
    for k, (v, off) in enumerate([(s, -1.5), (t, -0.5)]):
        ax.bar(xpos + off * w, piv[f"{v}_evtw"], w * 0.92, color=VENUE_COLORS[v],
               label=f"{v}, event-weighted", zorder=3)
    for k, (v, off) in enumerate([(s, 0.5), (t, 1.5)]):
        ax.bar(xpos + off * w, piv[f"{v}_eqw"], w * 0.92, facecolor="white",
               edgecolor=VENUE_COLORS[v], linewidth=0.9, hatch="////",
               label=f"{v}, equal-asset-weighted", zorder=3)
    ax.axhline(1.0, color=INK["muted"], lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.annotate("calibration target\n1% per tail", xy=(len(feats) - 0.62, 1.0),
                xytext=(0.99, 0.42), textcoords="axes fraction",
                fontsize=6.5, color=INK["secondary"], ha="right", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=INK["muted"],
                                shrinkA=2, shrinkB=2))
    ax.set_xticks(xpos); ax.set_xticklabels(feats)
    _style(ax, "C  Mass in reserved out-of-range bins", "feature", "% of events")
    ax.legend(frameon=False, fontsize=6.5, labelcolor=INK["primary"], loc="upper left")

    fig.suptitle("Week-2 gate diagnostics — "
                 f"{s} vs {t}, {cfg['dates']['start']} to {cfg['dates']['end']}",
                 fontsize=9.5, x=0.005, ha="left", color=INK["primary"])
    fig.text(0.005, -0.06,
             "A: the cross-venue transfer premise — the same asset's normalised depth "
             "agrees closely across venues. B: sequence-length metadata for H3; the "
             "venue medians differ by ~3x,\nagainst the ~19x cross-geography spread in "
             "TradeFM Table 6. C: reserved bins absorb more target-venue mass for dt and "
             "dp, but much of the gap is an asset-mix effect —\nthe equal-asset-weighted "
             "bars shrink the dt ratio from 3.6x to 1.6x.",
             fontsize=6.5, color=INK["secondary"], ha="left", va="top")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out = REPO / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_gate_diagnostics.{ext}", facecolor="white")
    print(f"wrote {out.relative_to(REPO)}/fig_gate_diagnostics.pdf (+.png)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    main(ap.parse_args().config)
