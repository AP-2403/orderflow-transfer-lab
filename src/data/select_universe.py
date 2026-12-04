"""Select and freeze the 60-symbol universe (DATA.md "Universe selection").

Rule, fixed before looking at any result:

1.  **Candidates** — every USDT spot symbol trading on the source venue.
2.  **Liquidity measure** — total quote-asset (USDT) volume over a fixed 30-day
    lookback that PREDATES the training period, taken from daily klines. Notional,
    not base units, for the same reason the size feature is notional (METHODS.md §1
    divergence 1): base units are not comparable across assets.
3.  **Eligibility** — trade archives must exist on BOTH venues at the FIRST and LAST
    day of the study period. Archive availability, not exchange-API listing status,
    is the operative test: a symbol can be live today with no archives for Jan 2025,
    or delisted today with complete archives. What matters is whether the data can
    be pulled for the study window.
4.  **Tiering** — rank eligible symbols by lookback notional, descending, then take
    the **top 20** (high), the **central 20** (medium), and the **bottom 20** (low).

On (4), and why an earlier version of this file was wrong. The first implementation
split the eligible set into terciles and took the central 20 of each. That put the
"high" tier at ranks 16-35 and excluded BTC, ETH, XRP and SOL — which is not what
"20 high-liquidity symbols" means. DATA.md's wording is the plain one: the high tier
is the 20 most liquid. The tercile-central rule was a spec misreading, corrected here
before any data was pulled or any model trained; both versions are recorded in
STATUS.md. Top/central/bottom also maximises the liquidity contrast the `i_liq`
conditioning axis depends on, and keeps the dev slice's high tier (BTC, ETH) inside
the universe.

Note the eligibility filter in (3) already removes most genuinely illiquid symbols —
only 155 of 490 candidates survive it — so "low" here means low among dual-listed
symbols with complete archives, not low in absolute terms. Stated so the tier labels
are not over-read.

Once written, `configs/universe.yaml` is FROZEN per PRE-REGISTRATION.md. Later drops
require a logged reason in that file; the universe is never re-optimised.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import io
import json
import zipfile

import pandas as pd
import requests

from .common import REPO, get_venue, load_config

TIMEOUT = 30


def binance_usdt_symbols() -> list[str]:
    r = requests.get("https://api.binance.com/api/v3/exchangeInfo?permissions=SPOT",
                     timeout=60)
    r.raise_for_status()
    return sorted(s["symbol"] for s in r.json()["symbols"]
                  if s["status"] == "TRADING" and s["quoteAsset"] == "USDT")


def lookback_notional(sym: str, month: str) -> tuple[float, int]:
    """(total quote volume, days with data) from monthly 1d klines."""
    url = (f"https://data.binance.vision/data/spot/monthly/klines/"
           f"{sym}/1d/{sym}-1d-{month}.zip")
    try:
        r = requests.get(url, timeout=TIMEOUT)
        if r.status_code != 200:
            return 0.0, 0
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            with z.open(z.namelist()[0]) as fh:
                df = pd.read_csv(fh, header=None)
        # some months ship a header row
        if not str(df.iloc[0, 0]).replace("-", "").isdigit():
            df = df.iloc[1:]
        qv = pd.to_numeric(df[7], errors="coerce").fillna(0.0)   # quote_asset_volume
        return float(qv.sum()), int(len(df))
    except Exception:
        return 0.0, 0


def archives_present(cfg, asset: str, days: list[dt.date]) -> bool:
    """Trade archives readable on BOTH venues on every probe day."""
    quote = cfg["quote"]
    for vname in (cfg["source_venue"], cfg["target_venue"]):
        venue = get_venue(cfg, vname)
        for d in days:
            try:
                r = requests.head(venue.url(asset, quote, d), timeout=TIMEOUT,
                                  allow_redirects=True)
                if r.status_code != 200 or int(r.headers.get("Content-Length", 0)) == 0:
                    return False
            except Exception:
                return False
    return True


def main(cfg_path="configs/data_dev.yaml", lookback_month="2024-12", workers=16,
         out="configs/universe.yaml"):
    cfg = load_config(cfg_path)
    si = cfg["split_intent"]
    period_start = dt.date.fromisoformat(si["train"][0])
    period_end = dt.date.fromisoformat(si["test"][1])
    assert dt.date.fromisoformat(f"{lookback_month}-01") < period_start, \
        "lookback must predate the training period"

    print(f"[universe] lookback {lookback_month} (predates train start {period_start})")
    cands = binance_usdt_symbols()
    print(f"[universe] {len(cands)} USDT spot symbols on the source venue")

    print("[universe] measuring 30-day quote notional from daily klines...")
    vol = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(lookback_notional, s, lookback_month): s for s in cands}
        for i, f in enumerate(cf.as_completed(futs), 1):
            s = futs[f]
            v, n = f.result()
            if v > 0 and n >= 28:            # needs near-full month of data
                vol[s] = v
            if i % 100 == 0:
                print(f"    {i}/{len(cands)}", flush=True)
    print(f"[universe] {len(vol)} symbols with a full lookback month")

    ranked = sorted(vol.items(), key=lambda kv: -kv[1])
    assets_ranked = [s[:-4] for s, _ in ranked]        # strip USDT -> base asset

    print(f"[universe] checking archives on BOTH venues at {period_start} and "
          f"{period_end} ...")
    probe = [period_start, period_end]
    eligible = []
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(archives_present, cfg, a, probe): a for a in assets_ranked}
        res = {}
        for i, f in enumerate(cf.as_completed(futs), 1):
            res[futs[f]] = f.result()
            if i % 100 == 0:
                print(f"    {i}/{len(assets_ranked)}", flush=True)
    eligible = [a for a in assets_ranked if res.get(a)]   # keeps rank order
    print(f"[universe] {len(eligible)} eligible on both venues for the whole period")

    n = len(eligible)
    if n < 60:
        raise RuntimeError(f"only {n} eligible symbols; cannot select 60")
    mid = n // 2
    picked = {"high": eligible[:20],
              "medium": eligible[mid - 10:mid + 10],
              "low": eligible[-20:]}
    tiers = picked   # tercile bookkeeping no longer used; kept for the printout below
    notional = {s[:-4]: v for s, v in ranked}

    print(f"\n{'tier':8} {'n_tercile':>10} {'picked':>7}  notional range (USDT, 30d)")
    rows = []
    for t in ("high", "medium", "low"):
        p = picked[t]
        print(f"  {t:6} {len(p):>10} {len(p):>7}  "
              f"{notional[p[0]]:,.0f} .. {notional[p[-1]]:,.0f}")
        for a in p:
            rows.append({"asset": a, "tier": t, "rank": eligible.index(a) + 1,
                         "lookback_notional_usdt": notional[a]})
    df = pd.DataFrame(rows)

    body = {
        "name": "universe_v1",
        "FROZEN": True,
        "frozen_on": dt.date.today().isoformat(),
        "selection_rule": (
            "USDT spot on source venue; 30-day quote notional from daily klines over "
            "a lookback predating the training period; archives required on BOTH "
            "venues at period start and end; then rank top-20 (high) / central-20 "
            "(medium) / bottom-20 (low)"),
        "lookback_month": lookback_month,
        "period_probed": [str(period_start), str(period_end)],
        "n_candidates": len(cands),
        "n_with_full_lookback": len(vol),
        "n_eligible_both_venues": len(eligible),
        "quote": cfg["quote"],
        "symbols": [{"asset": r["asset"], "tier": r["tier"], "rank": int(r["rank"]),
                     "lookback_notional_usdt": float(r["lookback_notional_usdt"])}
                    for r in rows],
    }
    import yaml
    hdr = ("# FROZEN UNIVERSE — 60 symbols. PRE-REGISTRATION.md: frozen before Week 4,\n"
           "# never re-optimised. A later drop requires a logged reason in that file.\n"
           "# Generated by src/data/select_universe.py; see that module for the rule.\n\n")
    (REPO / out).write_text(hdr + yaml.safe_dump(body, sort_keys=False, width=100))
    df.to_csv(REPO / "results" / "gate" / "universe_selection.csv", index=False)
    print(f"\n[universe] wrote {out} ({len(rows)} symbols)")
    return df, body


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    ap.add_argument("--lookback-month", default="2024-12")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="configs/universe.yaml")
    a = ap.parse_args()
    main(a.config, a.lookback_month, a.workers, a.out)
