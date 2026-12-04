"""Shared config, paths, and venue adapters for the data pipeline.

Venue adapters live here rather than in normalize.py so that every venue-specific
fact (URL pattern, timestamp unit, file day boundary, aggressor-side convention)
is stated in exactly one place. DATA.md warns that normalize is where the bugs
will be; concentrating the venue differences is the mitigation.
"""
from __future__ import annotations

import datetime as dt
import pathlib
from dataclasses import dataclass

import pandas as pd
import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- config
def load_config(path: str | pathlib.Path = "configs/data_dev.yaml") -> dict:
    p = pathlib.Path(path)
    if not p.is_absolute():
        p = REPO / p
    with open(p) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_path"] = str(p)
    return cfg


def save_config(cfg: dict) -> None:
    """Write a config back, preserving its path. Used to persist calibrated halflives."""
    p = pathlib.Path(cfg["_path"])
    out = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with open(p, "w") as fh:
        yaml.safe_dump(out, fh, sort_keys=False, default_flow_style=False, width=100)


def date_range(cfg: dict) -> list[dt.date]:
    a = dt.date.fromisoformat(cfg["dates"]["start"])
    b = dt.date.fromisoformat(cfg["dates"]["end"])
    return [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]


def calibration_range(cfg: dict) -> list[dt.date]:
    """Days the tokenizer and the EW-VWAP halflife are calibrated on.

    METHODS.md §2.1 fixes this to the first 30 days of the SOURCE venue, frozen
    thereafter. On the dev config `dates` happened to equal that window, so using
    `date_range` there was accidentally correct; on the full 273-day config it is
    not, and fitting bin edges on the whole period would leak the val/test period
    into the tokenizer. `tokenizer.calibration_dates` states the window explicitly
    and this is the only place it is resolved.
    """
    cd = cfg.get("tokenizer", {}).get("calibration_dates")
    if not cd:
        return date_range(cfg)
    a, b = dt.date.fromisoformat(cd[0]), dt.date.fromisoformat(cd[1])
    return [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]


def tier_of(cfg: dict) -> dict[str, str]:
    return {s["asset"]: s["tier"] for s in cfg["symbols"]}


def assets(cfg: dict) -> list[str]:
    return [s["asset"] for s in cfg["symbols"]]


def path(cfg: dict, key: str, *parts) -> pathlib.Path:
    return REPO / cfg["paths"][key] / pathlib.Path(*[str(p) for p in parts])


# --------------------------------------------------------------------------- venues
@dataclass(frozen=True)
class Venue:
    name: str
    timestamp_unit: str          # 'us' | 'ms'
    day_offset_hours: int        # UTC offset of the archive's day boundary

    def url(self, asset: str, quote: str, day: dt.date) -> str:
        raise NotImplementedError

    def local_name(self, asset: str, quote: str, day: dt.date) -> str:
        return f"{self.name}-{asset}{quote}-{day.isoformat()}.zip"

    def read(self, zip_path: pathlib.Path, asset: str) -> pd.DataFrame:
        """Return canonical columns: ts_us(int64), price(float64), qty(float64),
        aggressor(int8: 0=buy-taker, 1=sell-taker). Unsorted is fine."""
        raise NotImplementedError


class Binance(Venue):
    """data.binance.vision spot daily trades.

    Header-less CSV: trade_id, price, qty, quote_qty, time, is_buyer_maker, is_best_match
    `time` is MICROSECONDS (verified 2026-08-13; older archives used ms, so the
    unit is asserted at parse time rather than assumed).
    Day boundary is true UTC midnight.
    is_buyer_maker=True  => the buyer was resting => the SELLER aggressed => aggressor=1.
    """

    def url(self, asset, quote, day):
        sym = f"{asset}{quote}"
        return (f"https://data.binance.vision/data/spot/daily/trades/"
                f"{sym}/{sym}-trades-{day.isoformat()}.zip")

    def read(self, zip_path, asset):
        df = pd.read_csv(
            zip_path, header=None, compression="zip",
            names=["trade_id", "price", "qty", "quote_qty", "time",
                   "is_buyer_maker", "is_best_match"],
            dtype={"price": "float64", "qty": "float64", "time": "int64"},
        )
        # Some Binance archives ship WITH a header row; detect and drop.
        if not str(df["trade_id"].iloc[0]).lstrip("-").isdigit():
            df = df.iloc[1:].reset_index(drop=True)
            df = df.astype({"price": "float64", "qty": "float64", "time": "int64"})
        t = df["time"].to_numpy()
        df["ts_us"] = _to_us(t, "binance", zip_path)
        bm = df["is_buyer_maker"]
        if bm.dtype == object:
            bm = bm.astype(str).str.strip().str.lower().isin(["true", "1"])
        df["aggressor"] = bm.astype("int8")           # buyer maker => seller aggressed
        return df[["ts_us", "price", "qty", "aggressor"]]


class OKX(Venue):
    """static.okx.com daily trade records.

    CSV with header: instrument_name, trade_id, side, price, size, created_time
    `created_time` is MILLISECONDS.
    Day boundary is UTC+8 midnight: the file dated D covers [D-1 16:00Z, D 16:00Z).
    `side` is already the TAKER side, so aggressor = (side == 'sell').
    """

    def url(self, asset, quote, day):
        return (f"https://static.okx.com/cdn/okex/traderecords/trades/daily/"
                f"{day.strftime('%Y%m%d')}/{asset}-{quote}-trades-{day.isoformat()}.zip")

    def read(self, zip_path, asset):
        df = pd.read_csv(zip_path, compression="zip",
                         dtype={"price": "float64", "size": "float64",
                                "created_time": "int64", "side": "string"})
        need = {"side", "price", "size", "created_time"}
        missing = need - set(df.columns)
        if missing:
            raise ValueError(f"{zip_path.name}: OKX schema missing {missing}; got {list(df.columns)}")
        df["ts_us"] = _to_us(df["created_time"].to_numpy(), "okx", zip_path)
        side = df["side"].str.strip().str.lower()
        bad = ~side.isin(["buy", "sell"])
        if bad.any():
            raise ValueError(f"{zip_path.name}: unexpected side values {side[bad].unique()[:5]}")
        df["aggressor"] = side.eq("sell").astype("int8")
        return df.rename(columns={"size": "qty"})[["ts_us", "price", "qty", "aggressor"]]


def _to_us(t, venue_name: str, src) -> "pd.Series":
    """Convert a raw integer epoch column to microseconds, asserting the magnitude
    matches the declared unit. Guards against an archive silently changing units,
    which would shift every timestamp by 1000x and be invisible downstream."""
    import numpy as np
    t = np.asarray(t, dtype="int64")
    if t.size == 0:
        return pd.Series(t, dtype="int64")
    med = int(np.median(t))
    digits = len(str(abs(med)))
    if digits == 16:        # microseconds
        return pd.Series(t, dtype="int64")
    if digits == 13:        # milliseconds
        return pd.Series(t * 1000, dtype="int64")
    if digits == 10:        # seconds
        return pd.Series(t * 1_000_000, dtype="int64")
    raise ValueError(f"{src}: cannot infer timestamp unit for {venue_name}: "
                     f"median={med} ({digits} digits)")


def get_venue(cfg: dict, name: str) -> Venue:
    v = cfg["venues"][name]
    cls = {"binance_spot_trades": Binance, "okx_daily_trades": OKX}[v["kind"]]
    return cls(name=name,
               timestamp_unit=v["timestamp_unit"],
               day_offset_hours=v["file_day_boundary_utc_offset_hours"])


def source_files_for_utc_day(venue: Venue, day: dt.date) -> list[dt.date]:
    """Which archive files must be read to cover the true UTC day `day`.

    A venue whose archive day starts at UTC+k midnight publishes file D covering
    [D-1, (24-k)h .. D, (24-k)h) in UTC. For k>0 the UTC day D therefore straddles
    files D and D+1. This is why OKX needs two files per UTC day; getting it wrong
    silently compares an 8-hour-shifted window across venues.
    """
    if venue.day_offset_hours == 0:
        return [day]
    return [day, day + dt.timedelta(days=1)]


def utc_day_bounds_us(day: dt.date) -> tuple[int, int]:
    start = dt.datetime.combine(day, dt.time.min, tzinfo=dt.timezone.utc)
    end = start + dt.timedelta(days=1)
    return int(start.timestamp() * 1_000_000), int(end.timestamp() * 1_000_000)
