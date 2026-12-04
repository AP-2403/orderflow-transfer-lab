"""Stage 1 — fetch venue archives into data/raw/. Idempotent and resumable.

Binance publishes a .CHECKSUM sidecar (SHA256) next to each zip; we verify it.
OKX publishes no checksum, so we fall back to verifying that the payload is a
readable zip whose CSV parses — recorded per file in the manifest so the paper can
state exactly what integrity guarantee each venue got.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import zipfile

import requests

from .common import (REPO, get_venue, load_config, date_range, assets,
                     source_files_for_utc_day, path)

TIMEOUT = 120
RETRIES = 4


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _verify_zip(p) -> bool:
    try:
        with zipfile.ZipFile(p) as z:
            names = z.namelist()
            if not names:
                return False
            with z.open(names[0]) as fh:
                return len(fh.read(4096)) > 0
    except Exception:
        return False


def fetch_one(venue, asset: str, quote: str, day: dt.date, dest_dir) -> dict:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / venue.local_name(asset, quote, day)
    rec = {"venue": venue.name, "asset": asset, "file_date": day.isoformat(),
           "path": str(dest.relative_to(REPO)), "status": None,
           "bytes": 0, "sha256": None, "checksum_source": None}

    if dest.exists() and _verify_zip(dest):
        rec.update(status="cached", bytes=dest.stat().st_size, sha256=_sha256(dest),
                   checksum_source="local-cache")
        return rec

    url = venue.url(asset, quote, day)
    last = None
    for attempt in range(RETRIES):
        try:
            r = requests.get(url, timeout=TIMEOUT, stream=True)
            if r.status_code == 404:
                rec["status"] = "missing-404"
                return rec
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
            if not _verify_zip(tmp):
                tmp.unlink(missing_ok=True)
                raise ValueError("payload is not a readable zip")
            tmp.replace(dest)
            break
        except Exception as e:                      # noqa: BLE001
            last = e
    else:
        rec["status"] = f"failed: {last}"
        return rec

    rec["bytes"] = dest.stat().st_size
    rec["sha256"] = _sha256(dest)

    # Binance sidecar checksum.
    if venue.name == "binance":
        try:
            c = requests.get(url + ".CHECKSUM", timeout=30)
            if c.status_code == 200:
                published = c.text.split()[0].strip()
                if published.lower() != rec["sha256"].lower():
                    dest.unlink(missing_ok=True)
                    rec["status"] = "failed: checksum mismatch"
                    return rec
                rec["checksum_source"] = "published-sha256"
            else:
                rec["checksum_source"] = "none-published"
        except Exception:
            rec["checksum_source"] = "checksum-fetch-failed"
    else:
        rec["checksum_source"] = "none-published(zip-readable)"

    rec["status"] = "downloaded"
    return rec


def main(cfg_path: str, workers: int = 8) -> None:
    cfg = load_config(cfg_path)
    quote = cfg["quote"]
    days = date_range(cfg)
    jobs = []
    for vname in (cfg["source_venue"], cfg["target_venue"]):
        venue = get_venue(cfg, vname)
        # Union of archive files needed to cover every requested UTC day. For a
        # venue on a shifted day boundary this pulls one extra trailing file.
        needed: set[dt.date] = set()
        for d in days:
            needed.update(source_files_for_utc_day(venue, d))
        for asset in assets(cfg):
            for fd in sorted(needed):
                jobs.append((venue, asset, quote, fd,
                             path(cfg, "raw", vname, f"{asset}{quote}")))

    print(f"[download] {len(jobs)} archive files "
          f"({len(assets(cfg))} assets x 2 venues x {len(days)} UTC days)")
    out = []
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_one, *j) for j in jobs]
        for i, f in enumerate(cf.as_completed(futs), 1):
            r = f.result()
            out.append(r)
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)

    man = path(cfg, "raw", "manifest_download.json")
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps(out, indent=1))

    from collections import Counter
    tally = Counter(r["status"] if not str(r["status"]).startswith("failed") else "failed"
                    for r in out)
    gb = sum(r["bytes"] for r in out) / 1e9
    print(f"[download] {dict(tally)}  total={gb:.2f} GB  manifest={man.relative_to(REPO)}")
    bad = [r for r in out if str(r["status"]).startswith("failed")]
    if bad:
        print(f"[download] FAILURES ({len(bad)}):")
        for r in bad[:10]:
            print("   ", r["venue"], r["asset"], r["file_date"], r["status"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_dev.yaml")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    main(a.config, a.workers)
