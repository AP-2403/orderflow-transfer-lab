"""Estimate the event count of the FULL train/val/test period, before pulling it.

`PLAN.md` assumes the full pull is ~20x the 30-day dev slice. That assumption sets
the token budget, which in turn sets whether the registered 60.55M-parameter model is
a defensible capacity choice: at ~20 tokens/param (Chinchilla, which TradeFM itself
cites) 60.55M wants ~1.2B events. If the real pull lands materially short, the
capacity choice deserves a second look BEFORE five seeds are spent on it, and the
4-epoch repeated-data ablation becomes more load-bearing than planned.

Method: HEAD every archive file over the full period for the dev-slice assets to get
compressed bytes without downloading, then convert bytes -> order events using the
bytes-per-event ratio measured on the 30 days already on disk. Cheap (HEAD only) and
grounded in measured data rather than a guess.

Reports per venue and in aggregate, and states tokens/param against both the
registered 60.55M and the 11.2M dev model.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json

import pandas as pd
import requests

from .common import (REPO, assets, date_range, get_venue, load_config, path,
                     source_files_for_utc_day, tier_of)


def measured_bytes_per_event(cfg) -> dict:
    """Compressed archive bytes per ORDER EVENT, measured on the dev slice."""
    man = json.loads((path(cfg, "raw", "manifest_download.json")).read_text())
    norm = json.loads((path(cfg, "processed", "manifest_normalize.json")).read_text())
    ev = {}
    for r in norm:
        if r.get("status") == "ok":
            ev[(r["venue"], r["asset"])] = ev.get((r["venue"], r["asset"]), 0) + r["events"]
    by = {}
    for r in man:
        if r.get("bytes"):
            k = (r["venue"], r["asset"])
            by[k] = by.get(k, 0) + r["bytes"]
    out = {}
    for k in ev:
        if k in by and ev[k]:
            out[k] = by[k] / ev[k]
    return out


def head_size(url, timeout=20):
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True)
        return int(r.headers.get("Content-Length", 0)) if r.status_code == 200 else 0
    except Exception:
        return 0


def main(cfg_path="configs/data_dev.yaml", workers=16):
    cfg = load_config(cfg_path)
    bpe = measured_bytes_per_event(cfg)
    quote = cfg["quote"]

    si = cfg["split_intent"]
    lo = dt.date.fromisoformat(si["train"][0])
    hi = dt.date.fromisoformat(si["test"][1])
    days = [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 1)]
    print(f"[estimate] full period {lo} .. {hi} = {len(days)} calendar days "
          f"(dev slice was {len(date_range(cfg))})")

    jobs = []
    for vname in (cfg["source_venue"], cfg["target_venue"]):
        venue = get_venue(cfg, vname)
        needed = set()
        for d in days:
            needed.update(source_files_for_utc_day(venue, d))
        for asset in assets(cfg):
            for fd in sorted(needed):
                jobs.append((vname, asset, venue.url(asset, quote, fd)))

    print(f"[estimate] HEAD-ing {len(jobs):,} archive URLs (no downloads)...")
    sizes = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(head_size, u): (v, a) for v, a, u in jobs}
        done = 0
        for f in cf.as_completed(futs):
            v, a = futs[f]
            sizes[(v, a)] = sizes.get((v, a), 0) + f.result()
            done += 1
            if done % 500 == 0:
                print(f"    {done:,}/{len(jobs):,}", flush=True)

    rows = []
    for (v, a), b in sorted(sizes.items()):
        r = bpe.get((v, a))
        rows.append({"venue": v, "asset": a, "tier": tier_of(cfg)[a],
                     "full_bytes": b, "bytes_per_event": r,
                     "est_events": (b / r) if r else float("nan")})
    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:14,.0f}"))

    tot = df.est_events.sum()
    src = df.loc[df.venue == cfg["source_venue"], "est_events"].sum()
    dev_src = 45_536_690        # measured source-venue events on the 30-day slice
    print(f"\n  estimated events, both venues : {tot:,.0f}")
    print(f"  estimated events, source only : {src:,.0f}")
    print(f"  dev slice, source only        : {dev_src:,.0f}")
    print(f"  scale-up factor (source)      : {src/dev_src:.1f}x   "
          f"(PLAN.md assumes ~20x)")

    print("\n  tokens/parameter, source venue only (1 event = 1 composite token):")
    for name, n in [("registered 60.55M", 60_552_864), ("dev_small 11.2M", 11_205_456)]:
        print(f"    {name:20} {src/n:6.1f} tok/param   "
              f"(Chinchilla ~20; TradeFM cites it and lands at ~20)")

    out = REPO / "results" / "gate" / "full_pull_estimate.csv"
    df.to_csv(out, index=False)
    (REPO / "results" / "gate" / "full_pull_estimate.json").write_text(json.dumps({
        "period": [str(lo), str(hi)], "calendar_days": len(days),
        "est_events_all_venues": float(tot), "est_events_source": float(src),
        "dev_slice_source_events": dev_src, "scale_up_source": float(src / dev_src),
        "tokens_per_param_60_55M": float(src / 60_552_864),
        "tokens_per_param_11_2M": float(src / 11_205_456),
        "method": "HEAD content-length over the full period x measured bytes/event "
                  "from the 30-day slice",
    }, indent=1))
    print(f"\n  -> {out.relative_to(REPO)}")
    return df


# Candidate pool for the Week-4 universe. NOT the frozen universe — `DATA.md` freezes
# 60 symbols by a 30-day-notional liquidity rule, and that selection belongs to Week 4.
# This is only a capacity-planning estimate, because the period-only figure above
# covers 6 assets while the real pull covers 60, and the two answers differ enough to
# change whether the registered 60.55M is a defensible size.
CANDIDATES = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "LINK", "AVAX", "LTC", "DOT",
              "XLM", "ALGO", "FIL", "SAND", "IOTA", "EOS", "ETC", "GRT", "ONT", "MANA",
              "KNC", "NEO", "CHZ", "ZRX", "ENJ", "ZIL", "QTUM", "ICX", "BAT", "MANA",
              "ATOM", "NEAR", "APT", "ARB", "OP", "INJ", "SUI", "TIA", "SEI", "RUNE",
              "AAVE", "UNI", "MKR", "COMP", "SNX", "CRV", "YFI", "SUSHI", "1INCH",
              "BAL", "ZEN", "DASH", "WAVES", "OMG", "LRC", "STORJ", "ANKR", "CELR",
              "SKL", "OCEAN"]


def universe_projection(cfg, dates, workers=16):
    """Bytes/day across a 60-symbol candidate pool vs the 6 dev assets.

    Sampled on several dates across the period so the ratio is not read off a single
    day. Only the RATIO is used; absolute events still come from the measured
    bytes-per-event on the dev slice.
    """
    quote = cfg["quote"]
    venue = get_venue(cfg, cfg["source_venue"])
    uniq = sorted(set(CANDIDATES))
    jobs = [(s, venue.url(s, quote, d)) for s in uniq for d in dates]
    tot = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(head_size, u): s for s, u in jobs}
        for f in cf.as_completed(futs):
            s = futs[f]
            tot[s] = tot.get(s, 0) + f.result()
    listed = {s: b for s, b in tot.items() if b > 0}
    dev6 = sum(listed.get(a, 0) for a in assets(cfg))
    top60 = dict(sorted(listed.items(), key=lambda kv: -kv[1])[:60])
    return {"n_listed": len(listed), "n_used": len(top60),
            "bytes_dev6": dev6, "bytes_top60": sum(top60.values()),
            "ratio": (sum(top60.values()) / dev6) if dev6 else float("nan"),
            "dates": [str(d) for d in dates]}


def frozen_universe_projection(cfg, uni_path="configs/universe.yaml", workers=24):
    """Tokens/param for the ACTUAL frozen universe over the full period.

    Supersedes the candidate-pool estimate: that one used a liquid-skewed pool and
    checked listing on the source venue only, so it was an upper bound. This reads
    the frozen list and HEADs every archive over the whole period on both venues.

    Bytes are converted to events with the per-TIER bytes-per-event ratio measured on
    the dev slice, because the ratio varies systematically with liquidity (56 B/event
    for BTC against 25 for ZRX — busier symbols pack more, smaller trades per row).
    """
    import yaml
    uni = yaml.safe_load(open(REPO / uni_path))
    quote = uni["quote"]
    si = cfg["split_intent"]
    lo = dt.date.fromisoformat(si["train"][0])
    hi = dt.date.fromisoformat(si["test"][1])
    days = [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 1)]

    bpe = measured_bytes_per_event(cfg)
    tiers_dev = tier_of(cfg)
    tier_bpe = {}
    for v in (cfg["source_venue"], cfg["target_venue"]):
        for t in ("high", "medium", "low"):
            vals = [bpe[(vv, a)] for (vv, a) in bpe if vv == v and tiers_dev.get(a) == t]
            tier_bpe[(v, t)] = sum(vals) / len(vals) if vals else None
    # dev slice has no 'low' on some venues if an asset was dropped; fall back
    for k, val in list(tier_bpe.items()):
        if val is None:
            tier_bpe[k] = sum(x for (vv, _), x in
                              [((a, b), c) for (a, b), c in tier_bpe.items() if c]
                              if vv == k[0]) or 30.0

    jobs = []
    for s in uni["symbols"]:
        for vname in (cfg["source_venue"], cfg["target_venue"]):
            venue = get_venue(cfg, vname)
            need = set()
            for d in days:
                need.update(source_files_for_utc_day(venue, d))
            for fd in sorted(need):
                jobs.append((vname, s["asset"], s["tier"], venue.url(s["asset"], quote, fd)))

    print(f"[frozen] HEAD-ing {len(jobs):,} archives for {len(uni['symbols'])} frozen "
          f"symbols x {len(days)} days x 2 venues (no downloads)...")
    agg = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(head_size, u): (v, a, t) for v, a, t, u in jobs}
        done = 0
        for f in cf.as_completed(futs):
            k = futs[f]
            agg[k] = agg.get(k, 0) + f.result()
            done += 1
            if done % 2000 == 0:
                print(f"    {done:,}/{len(jobs):,}", flush=True)

    rows = []
    for (v, a, t), b in agg.items():
        r = tier_bpe[(v, t)]
        rows.append({"venue": v, "asset": a, "tier": t, "bytes": b,
                     "bytes_per_event": r, "est_events": b / r if r else float("nan")})
    df = pd.DataFrame(rows)
    src = df.loc[df.venue == cfg["source_venue"], "est_events"].sum()
    tot = df.est_events.sum()
    gb = df.bytes.sum() / 1e9
    return df, {"est_events_source": float(src), "est_events_all": float(tot),
                "download_gb": float(gb),
                "tok_per_param_60_55M": float(src / 60_552_864),
                "tok_per_param_11_2M": float(src / 11_205_456)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--universe", action="store_true",
                    help="also project a 60-symbol universe (capacity planning only)")
    ap.add_argument("--frozen", action="store_true",
                    help="project against the FROZEN configs/universe.yaml")
    a = ap.parse_args()
    if a.frozen:
        cfg = load_config(a.config)
        df, summ = frozen_universe_projection(cfg, workers=max(a.workers, 24))
        print("\n" + "=" * 78)
        print("FROZEN-UNIVERSE PROJECTION (configs/universe.yaml, full period)")
        print("=" * 78)
        by = df.groupby(["venue", "tier"], as_index=False).agg(
            est_events=("est_events", "sum"), gb=("bytes", lambda x: x.sum() / 1e9))
        print(by.to_string(index=False, float_format=lambda v: f"{v:16,.0f}"))
        print(f"\n  source-venue events : {summ['est_events_source']:,.0f}")
        print(f"  both venues         : {summ['est_events_all']:,.0f}")
        print(f"  download size       : {summ['download_gb']:,.1f} GB")
        print(f"\n  tok/param @ 60.55M registered : {summ['tok_per_param_60_55M']:6.1f}")
        print(f"  tok/param @ 11.2M dev_small   : {summ['tok_per_param_11_2M']:6.1f}")
        import json as _j
        (REPO / "results" / "gate" / "frozen_universe_projection.json").write_text(
            _j.dumps(summ, indent=1))
        df.to_csv(REPO / "results" / "gate" / "frozen_universe_projection.csv", index=False)
        raise SystemExit(0)
    df = main(a.config, a.workers)
    if a.universe:
        cfg = load_config(a.config)
        ds = [dt.date(2025, 1, 15), dt.date(2025, 5, 15), dt.date(2025, 9, 15)]
        print("\n" + "=" * 78)
        print("60-SYMBOL UNIVERSE PROJECTION (capacity planning; NOT the frozen universe)")
        print("=" * 78)
        u = universe_projection(cfg, ds, a.workers)
        src6 = df.loc[df.venue == cfg["source_venue"], "est_events"].sum()
        proj = src6 * u["ratio"]
        print(f"  sampled {u['n_listed']} listed symbols on {', '.join(u['dates'])}")
        print(f"  top-60 bytes / dev-6 bytes = {u['ratio']:.2f}x")
        print(f"  projected source events, 60 symbols x full period: {proj:,.0f}")
        for name, n in [("registered 60.55M", 60_552_864), ("dev_small 11.2M", 11_205_456)]:
            print(f"    {name:20} {proj/n:6.1f} tok/param")
        (REPO / "results" / "gate" / "universe_projection.json").write_text(
            json.dumps({**u, "projected_source_events": float(proj),
                        "tokens_per_param_60_55M": float(proj / 60_552_864)}, indent=1))
