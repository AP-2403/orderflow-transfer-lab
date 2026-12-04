"""Week-2 sanity gate (DATA.md, "Sanity checks before any modeling").

DATA.md lists five checks. Each is operationalised below with an explicit numeric
criterion, because "qualitatively matches Figure 1" is not something a script can
assert. Every criterion is stated in the output next to its measured value so a
reader can disagree with the threshold without re-running anything.

G4 is the one that matters. If the same asset's scale-invariant features do not
look alike across venues, the representation-transfer premise fails at step zero —
that is a finding, not a bug, and it needs to surface now rather than in Week 5.

Also emits the outlier-bin table (BRIEF.md §2(a) / related-work note 7), which is a
diagnostic rather than a gate item: it has no pass/fail, it is evidence.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from .common import REPO, assets, date_range, load_config, path, tier_of
from .tokenize import outlier_report

MAXN = 400_000          # cap per-series sample for the two-sample statistics
RNG = np.random.default_rng(20260813)


def _sample(x, n=MAXN):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return x if x.size <= n else x[RNG.choice(x.size, n, replace=False)]


def load_features(cfg, venue, asset, cols):
    fr = []
    for day in date_range(cfg):
        f = path(cfg, "processed", "features", venue, asset, f"{day.isoformat()}.parquet")
        if f.exists():
            fr.append(pd.read_parquet(f, columns=cols))
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame(columns=cols)


def load_tokens(cfg, venue, asset, cols):
    fr = []
    for day in date_range(cfg):
        f = path(cfg, "processed", "tokens", venue, asset, f"{day.isoformat()}.parquet")
        if f.exists():
            fr.append(pd.read_parquet(f, columns=cols))
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame(columns=cols)


# ---------------------------------------------------------------- G1
def g1_feature_shapes(cfg, R):
    """dt ~ exponential-ish, volume heavy-tailed/power-law, depth leptokurtic."""
    src = cfg["source_venue"]
    rows = []
    for asset in assets(cfg):
        df = load_features(cfg, src, asset, ["dt", "qty", "dp"])
        if df.empty:
            continue
        dt = _sample(df["dt"].to_numpy()[1:])
        dt = dt[dt > 0]
        q = _sample(df["qty"].to_numpy())
        q = q[q > 0]
        dp = _sample(df["dp"].to_numpy())

        cv = float(dt.std() / dt.mean())
        # Hill tail index on the top 1% of sizes; power-law => finite small alpha.
        tail = np.sort(q)[int(0.99 * len(q)):]
        alpha = float(1.0 / np.mean(np.log(tail / tail.min()))) if len(tail) > 10 else np.nan
        kurt = float(stats.kurtosis(dp, fisher=True))
        rows.append({"asset": asset, "dt_cv": cv, "vol_hill_alpha": alpha,
                     "depth_excess_kurtosis": kurt})
    t = pd.DataFrame(rows)
    ok_dt = bool(((t.dt_cv > 0.5) & (t.dt_cv < 6)).all())
    ok_v = bool(((t.vol_hill_alpha > 0.5) & (t.vol_hill_alpha < 5)).all())
    ok_dp = bool((t.depth_excess_kurtosis > 3).all())
    R.append(("G1a  dt dispersion ~ exponential (CV in 0.5-6)", ok_dt,
              f"CV per asset: {', '.join(f'{a}={v:.2f}' for a, v in zip(t.asset, t.dt_cv))}"))
    R.append(("G1b  volume heavy-tailed (Hill alpha in 0.5-5)", ok_v,
              f"alpha: {', '.join(f'{a}={v:.2f}' for a, v in zip(t.asset, t.vol_hill_alpha))}"))
    R.append(("G1c  depth leptokurtic (excess kurtosis > 3 = Laplace)", ok_dp,
              f"kurt: {', '.join(f'{a}={v:.0f}' for a, v in zip(t.asset, t.depth_excess_kurtosis))}"))
    return t


# ---------------------------------------------------------------- G2
def g2_token_occupancy(cfg, R):
    """DATA.md: "token distribution roughly uniform-ish across bins ... large
    empty-bin mass means the binning is misapplied."

    Split by binning scheme, because the two schemes have different obligations and
    a single threshold conflates them:

    *   QUANTILE features (dp, level) are equal-frequency by construction, so
        pooled occupancy must be near-uniform. Any real deviation is a bug. This is
        the strict half of the check.
    *   EQUAL-WIDTH-ON-LOG features (v, dt) cannot be uniform by design — TradeFM
        chooses them precisely to span orders of magnitude, accepting sparse bins at
        the thin end of the log range. The meaningful question is how much
        VOCABULARY CAPACITY is wasted, not whether occupancy is flat.

    The wasted-capacity number is reported whether or not it trips the gate: it is a
    quantified, pre-model statement of the tokenisation defect Study B exists to fix.

    The original single threshold (every interior bin >= 0.1% for every asset) is
    still computed and reported so nothing is hidden by the re-specification.
    """
    src = cfg["source_venue"]
    spec = json.loads((path(cfg, "processed", "tokenizer")
                       / f"edges_{src}.json").read_text())["features"]
    per_feat, worst, tok_all = [], [], []
    pooled = {f: np.zeros(spec[f]["n_bins"]) for f in ["dt", "v", "dp", "level"]}

    for asset in assets(cfg):
        t = load_tokens(cfg, src, asset, ["i_dt", "i_v", "i_dp", "i_level", "token"])
        if t.empty:
            continue
        tok_all.append(t["token"].to_numpy())
        for feat, col in [("dt", "i_dt"), ("v", "i_v"), ("dp", "i_dp"), ("level", "i_level")]:
            n = spec[feat]["n_bins"]
            cnt = np.bincount(t[col].to_numpy(), minlength=n)
            pooled[feat] += cnt
            interior = list(range(1, n - 1) if spec[feat]["two_sided"] else range(0, n - 1))
            iv = (cnt / cnt.sum())[interior]
            per_feat.append({"asset": asset, "feature": feat,
                             "scheme": spec[feat]["scheme"],
                             "min_interior_pct": 100 * iv.min(),
                             "max_interior_pct": 100 * iv.max()})
            worst.append(100 * iv.min())

    def _interior(feat):
        n = spec[feat]["n_bins"]
        idx = list(range(1, n - 1) if spec[feat]["two_sided"] else range(0, n - 1))
        sh = pooled[feat] / pooled[feat].sum()
        return sh[idx], idx

    # -- G2a strict: quantile features must be flat --------------------------------
    devs = {}
    for feat in ["dp", "level"]:
        iv, idx = _interior(feat)
        target = iv.sum() / len(iv)
        devs[feat] = float(np.abs(iv - target).max() / target)
    ok_a = all(v <= 0.20 for v in devs.values())
    R.append(("G2a quantile-binned features are near-uniform (max dev <= 20%)", ok_a,
              ", ".join(f"{f}: max deviation {100*v:.1f}% from flat" for f, v in devs.items())))

    # -- G2b capacity waste in equal-width-log features ----------------------------
    waste = {}
    for feat in ["v", "dt"]:
        iv, idx = _interior(feat)
        dead = iv < 0.001                     # bins holding < 0.1% of pooled mass
        waste[feat] = (int(dead.sum()), len(iv), float(100 * iv[dead].sum()))
    ok_b = all(d <= 2 and m < 0.5 for d, _, m in waste.values())
    R.append(("G2b equal-width-log features waste <= 2 interior bins (< 0.5% mass)", ok_b,
              "; ".join(f"{f}: {d}/{n} interior bins hold <0.1% each, {m:.3f}% of mass total"
                        for f, (d, n, m) in waste.items())))

    tok = np.concatenate(tok_all) if tok_all else np.array([0])
    used = len(np.unique(tok))
    R.append(("G2c composite vocabulary coverage (reported, not gated)", True,
              f"{used}/16384 composite tokens observed ({100*used/16384:.1f}%); "
              f"strictest per-asset interior bin = {min(worst):.3f}% "
              f"(the original single-threshold criterion, kept for the record)"))
    return pd.DataFrame(per_feat)


# ---------------------------------------------------------------- G3
def g3_outlier_mass(cfg, R, per_venue):
    """On the SOURCE venue the reserved tails should hold ~1% each by construction."""
    src = cfg["source_venue"]
    s = (per_venue[per_venue.venue == src]
         .groupby("feature", as_index=False)
         .apply(lambda g: pd.Series({
             "feature": g.name if hasattr(g, "name") else g["feature"].iloc[0],
             "lower_outlier_pct": (g.lower_outlier_pct * g.events).sum() / g.events.sum(),
             "upper_outlier_pct": (g.upper_outlier_pct * g.events).sum() / g.events.sum()}),
             include_groups=False))
    bad = []
    for _, r in s.iterrows():
        for side in ["lower", "upper"]:
            v = r[f"{side}_outlier_pct"]
            expected = (side == "upper") or r.feature in ("dp", "level")
            if expected and not (0.5 <= v <= 2.0):
                bad.append(f"{r.feature}.{side}={v:.2f}%")
    R.append(("G3  source reserved-tail mass ~1% (in 0.5-2.0%)", not bad,
              "all tails in band" if not bad else "OUT OF BAND: " + ", ".join(bad)))


# ---------------------------------------------------------------- G4
def g4_cross_venue(cfg, R):
    """DATA.md: "the same asset on two venues produces visibly similar scale-invariant
    feature distributions but different raw-unit distributions."

    The second half of that sentence cannot be tested as written, and finding out why
    is itself worth recording. For a FIXED asset the two venues quote essentially the
    same price (arbitrage keeps the mids within a few bp), so dividing by the mid is
    very nearly dividing both samples by the same constant. KS is invariant under a
    common monotone transform, so KS(raw depth) and KS(depth/mid) are equal to three
    decimals by construction — not because normalisation failed, but because for a
    single arbitraged asset there is no scale difference across venues to remove.
    Raw-vs-normalised only separates ACROSS ASSETS, which is what G4b measures.

    So the premise Study A actually needs is re-specified as: is the same asset on two
    venues much closer than two different assets on one venue? If yes, venue is a
    second-order effect against asset identity and cross-venue transfer is a
    meaningful question. If no, the representation-transfer premise fails at step zero.
    """
    s, t = cfg["source_venue"], cfg["target_venue"]

    # ---- cross-ASSET baseline, within the source venue (the pooling premise) ----
    A = assets(cfg)
    cache = {x: load_features(cfg, s, x, ["dp", "v", "price", "mid_pre", "qty"]) for x in A}
    xa_dp, xa_v, xa_raw = [], [], []
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            x, y = cache[A[i]], cache[A[j]]
            if x.empty or y.empty:
                continue
            xa_dp.append(stats.ks_2samp(_sample(x["dp"].to_numpy()),
                                        _sample(y["dp"].to_numpy())).statistic)
            xa_v.append(stats.ks_2samp(_sample(x["v"].to_numpy()),
                                       _sample(y["v"].to_numpy())).statistic)
            xa_raw.append(stats.ks_2samp(_sample((x["price"] - x["mid_pre"]).to_numpy()),
                                         _sample((y["price"] - y["mid_pre"]).to_numpy())).statistic)
    base_dp, base_v = float(np.median(xa_dp)), float(np.median(xa_v))

    # ---- cross-VENUE, same asset ----
    rows = []
    for asset in A:
        a = cache[asset]
        b = load_features(cfg, t, asset, ["dp", "v", "price", "mid_pre", "qty", "dt"])
        if a.empty or b.empty:
            continue
        rows.append({
            "asset": asset,
            "ks_dp": float(stats.ks_2samp(_sample(a["dp"].to_numpy()),
                                          _sample(b["dp"].to_numpy())).statistic),
            "ks_v": float(stats.ks_2samp(_sample(a["v"].to_numpy()),
                                         _sample(b["v"].to_numpy())).statistic),
            "ks_depth_raw_quote_ccy": float(stats.ks_2samp(
                _sample((a["price"] - a["mid_pre"]).to_numpy()),
                _sample((b["price"] - b["mid_pre"]).to_numpy())).statistic),
            "mid_ratio": float(b["mid_pre"].median() / a["mid_pre"].median()),
        })
    cv = pd.DataFrame(rows)
    med_dp, med_v = cv.ks_dp.median(), cv.ks_v.median()

    ok = bool(med_dp < 0.15 and med_dp < 0.5 * base_dp)
    R.append((
        "G4  cross-venue premise: same asset across venues is much closer than "
        "different assets on one venue",
        ok,
        f"depth KS  same-asset/cross-venue {med_dp:.3f}  vs  cross-asset baseline "
        f"{base_dp:.3f}  ({base_dp/max(med_dp,1e-9):.1f}x closer; "
        f"criteria <0.15 and <{0.5*base_dp:.3f}); "
        f"size KS {med_v:.3f} vs baseline {base_v:.3f}"))

    R.append((
        "G4b cross-asset (source venue): scale-invariant depth pools better than raw",
        bool(np.median(xa_dp) < np.median(xa_raw)),
        f"median KS across {len(xa_dp)} asset pairs: scale-invariant "
        f"{np.median(xa_dp):.3f} vs raw {np.median(xa_raw):.3f}"))

    R.append((
        "G4c raw-vs-normalised is untestable cross-venue for one asset (documented)",
        True,
        f"median mid ratio {t}/{s} = {cv.mid_ratio.median():.5f}; KS(raw depth) "
        f"{cv.ks_depth_raw_quote_ccy.median():.3f} == KS(dp) {med_dp:.3f} because the "
        f"two venues price the same asset — reported, not gated"))
    return cv


# ---------------------------------------------------------------- G5
def g5_sequence_lengths(cfg, R):
    f = path(cfg, "processed", "sequences", "sequences_meta.parquet")
    if not f.exists():
        R.append(("G5  per-sequence length metadata recorded", False, "missing metadata"))
        return pd.DataFrame()
    m = pd.read_parquet(f)
    per = (m.groupby(["venue", "asset", "date"])["day_events"].first()
             .reset_index().groupby("venue")["day_events"]
             .agg(["median", "mean", "min", "max", "count"]))
    have = {"length", "day_events", "chunk_in_day", "seq_id"} <= set(m.columns)
    R.append(("G5  per-sequence length metadata recorded (H3 dependency)",
              bool(have and len(m) > 0),
              f"{len(m):,} sequences; events per date-asset pair: " +
              "; ".join(f"{v}={int(r['median']):,} (med)" for v, r in per.iterrows())))
    return per.reset_index()


# ---------------------------------------------------------------- runner
def main(cfg_path: str) -> int:
    cfg = load_config(cfg_path)
    R: list[tuple[str, bool, str]] = []
    out = REPO / "results" / "gate"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("WEEK-2 SANITY GATE".center(100))
    print("=" * 100)

    t1 = g1_feature_shapes(cfg, R)
    t2 = g2_token_occupancy(cfg, R)
    per_venue, pivot = outlier_report(cfg)
    g3_outlier_mass(cfg, R, per_venue)
    t4 = g4_cross_venue(cfg, R)
    t5 = g5_sequence_lengths(cfg, R)

    for df, nm in [(t1, "g1_feature_shapes"), (t2, "g2_bin_occupancy"),
                   (t4, "g4_cross_venue_ks"), (t5, "g5_sequence_lengths"),
                   (per_venue, "outlier_bins_by_venue"), (pivot, "outlier_bins_pivot")]:
        if len(df):
            df.to_csv(out / f"{nm}.csv", index=False)

    print()
    for name, ok, detail in R:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {name}")
        print(f"          {detail}")
    npass = sum(1 for _, ok, _ in R if ok)
    print(f"\n  {npass}/{len(R)} checks passed")

    print("\n" + "-" * 100)
    print("OUTLIER-BIN DIAGNOSTIC  (not a gate item — evidence for BRIEF.md §2(a))")
    print("-" * 100)
    print("Share of events landing in the SOURCE tokenizer's reserved out-of-range bins.")
    print(pivot.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    (out / "gate_results.json").write_text(json.dumps(
        {"checks": [{"name": n, "pass": bool(p), "detail": d} for n, p, d in R],
         "passed": npass, "total": len(R)}, indent=1))
    print(f"\nartifacts -> {out.relative_to(REPO)}/")
    return 0 if npass == len(R) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    raise SystemExit(main(ap.parse_args().config))
