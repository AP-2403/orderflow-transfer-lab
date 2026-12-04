"""Standing diagnostics that must survive the 6 -> 60 asset scale-up.

Two things live here, both carried over from Week 2:

1.  `hill_alpha_report` — the size tail index. Week 2's Hill alpha (1.41-1.68) was
    measured on BASE-UNIT sizes, before decision 4 switched the size feature to
    quote notional. Gate check G1b is stated in terms of that number, so it has to
    be re-measured on the quantity actually being modelled.

2.  `composition_report` — per-asset event shares, true versus as-sampled. This is
    the diagnostic that caught the G3 calibration-sampling bug, where a per-symbol-
    day cap gave BTC 30.6% of the tokenizer fit against a 46.2% true event share.
    The same class of error recurs at every stage that subsamples or pools, and it
    gets *more* likely at 60 assets, not less, because the liquidity spread widens.
    Run it against any pooled statistic before trusting it.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .common import REPO, assets, date_range, load_config, path, tier_of


def hill_alpha(x: np.ndarray, tail_frac: float = 0.01) -> float:
    """Hill estimator on the upper tail. alpha small => heavy tail."""
    x = np.sort(x[np.isfinite(x) & (x > 0)])
    if x.size < 1000:
        return float("nan")
    tail = x[int((1 - tail_frac) * x.size):]
    return float(1.0 / np.mean(np.log(tail / tail.min())))


def hill_alpha_report(cfg: dict, venue: str | None = None, max_per_day: int = 200_000):
    """Tail index for base-unit size AND quote notional, per asset."""
    venue = venue or cfg["source_venue"]
    rng = np.random.default_rng(20260814)
    rows = []
    for asset in assets(cfg):
        qs, ns = [], []
        for day in date_range(cfg):
            f = path(cfg, "processed", "features", venue, asset, f"{day.isoformat()}.parquet")
            if not f.exists():
                continue
            df = pd.read_parquet(f, columns=["qty", "notional"])
            if len(df) > max_per_day:
                sel = rng.choice(len(df), max_per_day, replace=False)
                df = df.iloc[sel]
            qs.append(df["qty"].to_numpy())
            ns.append(df["notional"].to_numpy())
        if not qs:
            continue
        q, n = np.concatenate(qs), np.concatenate(ns)
        rows.append({
            "asset": asset, "tier": tier_of(cfg)[asset],
            "alpha_base_units": hill_alpha(q),
            "alpha_quote_notional": hill_alpha(n),
            "median_base_units": float(np.median(q)),
            "median_notional": float(np.median(n)),
        })
    return pd.DataFrame(rows)


def composition_report(cfg: dict, venue: str | None = None, cap: int | None = None):
    """True vs as-sampled per-asset event share.

    `cap` mimics a per-symbol-day subsample cap. With cap=None the sampled column
    equals the true column (uniform by event) and `distortion` is 1.00 everywhere,
    which is the state any pooled statistic should be in before it is trusted.
    """
    venue = venue or cfg["source_venue"]
    rows = []
    for asset in assets(cfg):
        true_n = samp_n = 0
        for day in date_range(cfg):
            f = path(cfg, "processed", "features", venue, asset, f"{day.isoformat()}.parquet")
            if not f.exists():
                continue
            n = pd.read_parquet(f, columns=["dt"]).shape[0]
            true_n += n
            samp_n += min(n, cap) if cap else n
        rows.append({"asset": asset, "tier": tier_of(cfg)[asset],
                     "true_events": true_n, "sampled_events": samp_n})
    df = pd.DataFrame(rows)
    df["true_share"] = df.true_events / df.true_events.sum()
    df["sampled_share"] = df.sampled_events / df.sampled_events.sum()
    df["distortion"] = df.sampled_share / df.true_share
    return df


def repeat_structure(cfg: dict, venue: str | None = None):
    """Repetition in consecutive events, at composite-token AND per-feature level.

    Bears on BRIEF.md §3(e), which asserts order flow is "genuinely, structurally
    repetitive" so a repetition penalty suppresses a real feature of the data. The
    composite-token rate is the quantity that actually matters for H4, because the
    published recipe applies its penalty to the composite token.

    Both levels are reported because they answer different questions: the composite
    rate says how often a repetition penalty would fire, the per-feature rates say
    how much genuine persistence exists for it to damage.
    """
    venue = venue or cfg["source_venue"]
    cols = ["token", "i_dt", "i_v", "i_dp", "i_a", "i_s"]
    rows = []
    for asset in assets(cfg):
        same = {c: 0 for c in cols}
        tot = 0
        runs = []
        for day in date_range(cfg):
            f = path(cfg, "processed", "tokens", venue, asset, f"{day.isoformat()}.parquet")
            if not f.exists():
                continue
            df = pd.read_parquet(f, columns=cols)
            if len(df) < 2:
                continue
            for c in cols:
                a = df[c].to_numpy()
                same[c] += int((a[1:] == a[:-1]).sum())
            t = df["token"].to_numpy()
            eq = t[1:] == t[:-1]
            tot += int(eq.size)
            brk = np.flatnonzero(np.r_[True, ~eq])
            runs.append(np.diff(np.r_[brk, len(t)]))
        if tot:
            r = np.concatenate(runs)
            rows.append({"asset": asset, "tier": tier_of(cfg)[asset],
                         "repeat_composite": same["token"] / tot,
                         "repeat_side": same["i_s"] / tot,
                         "repeat_action": same["i_a"] / tot,
                         "repeat_depth_bin": same["i_dp"] / tot,
                         "repeat_size_bin": same["i_v"] / tot,
                         "repeat_dt_bin": same["i_dt"] / tot,
                         "mean_run_len": float(r.mean()),
                         "max_run_len": int(r.max())})
    return pd.DataFrame(rows)


def main(cfg_path="configs/data_dev.yaml"):
    cfg = load_config(cfg_path)
    out = REPO / "results" / "gate"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("HILL TAIL INDEX — re-measured under the quote-notional size measure")
    print("=" * 92)
    h = hill_alpha_report(cfg)
    print(h.to_string(index=False, float_format=lambda v: f"{v:12.4g}"))
    lo, hi = h.alpha_quote_notional.min(), h.alpha_quote_notional.max()
    lo_b, hi_b = h.alpha_base_units.min(), h.alpha_base_units.max()
    print(f"\n  base units      alpha in [{lo_b:.2f}, {hi_b:.2f}]   (Week-2 G1b recorded 1.41-1.68)")
    print(f"  quote notional  alpha in [{lo:.2f}, {hi:.2f}]   <- the modelled quantity")
    print(f"  G1b band is 0.5-5: {'PASS' if (lo > 0.5 and hi < 5) else 'FAIL'} under quote notional")
    h.to_csv(out / "hill_alpha_by_size_measure.csv", index=False)

    print("\n" + "=" * 92)
    print("COMPOSITION — per-asset event share (the check that caught G3)")
    print("=" * 92)
    c = composition_report(cfg)
    print(c.to_string(index=False, float_format=lambda v: f"{v:12.4g}"))
    worst = float(np.abs(np.log(c.distortion)).max())
    print(f"\n  max |log distortion| = {worst:.4f} "
          f"({'uniform by event — no reweighting' if worst < 1e-9 else 'NON-UNIFORM'})")
    print(f"  liquidity spread across assets: "
          f"{c.true_events.max()/c.true_events.min():,.0f}x "
          f"(this widens at 60 assets, so re-run before trusting any pooled statistic)")
    c.to_csv(out / "composition_by_asset.csv", index=False)

    print("\n" + "=" * 92)
    print("REPEAT STRUCTURE — evidence for BRIEF.md §3(e)")
    print("=" * 92)
    r = repeat_structure(cfg)
    print(r.to_string(index=False, float_format=lambda v: f"{v:12.4g}"))
    print(f"\n  composite-token repeat rate {r.repeat_composite.mean():.1%} "
          f"(this is what a repetition penalty over composite tokens would fire on)")
    print(f"  per-feature persistence: side {r.repeat_side.mean():.1%}, "
          f"action {r.repeat_action.mean():.1%}, depth-bin {r.repeat_depth_bin.mean():.1%}, "
          f"size-bin {r.repeat_size_bin.mean():.1%}, dt-bin {r.repeat_dt_bin.mean():.1%}")
    r.to_csv(out / "repeat_structure.csv", index=False)

    (out / "diagnostics.json").write_text(json.dumps({
        "hill": h.to_dict("records"), "composition": c.to_dict("records"),
        "repeat": r.to_dict("records")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    main(ap.parse_args().config)
