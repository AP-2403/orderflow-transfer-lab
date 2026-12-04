"""Unit tests for the load-bearing bits of the data pipeline.

Run: .venv/bin/python -m tests.test_data_pipeline
No pytest dependency — these are assertions with a runner, so they can be run
from a bare environment.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data.common import _to_us, source_files_for_utc_day, utc_day_bounds_us, Binance, OKX  # noqa: E402
from src.data.midprice import ew_vwap, _ew_vwap_reference  # noqa: E402
from src.data.normalize import _aggregate  # noqa: E402
from src.data import tokenize as TK  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILS.append(name)


# ---------------------------------------------------------------- timestamp units
def test_timestamp_units():
    print("timestamp unit inference")
    check("microseconds preserved", _to_us(np.array([1735776000113701]), "b", "x")[0] == 1735776000113701)
    check("milliseconds scaled", _to_us(np.array([1735747200437]), "o", "x")[0] == 1735747200437000)
    check("seconds scaled", _to_us(np.array([1735747200]), "o", "x")[0] == 1735747200000000)
    try:
        _to_us(np.array([123]), "x", "x")
        check("rejects nonsense unit", False, "no raise")
    except ValueError:
        check("rejects nonsense unit", True)


# ---------------------------------------------------------------- day boundaries
def test_day_partitioning():
    import datetime as dt
    print("archive day boundary handling")
    b = Binance(name="binance", timestamp_unit="us", day_offset_hours=0)
    o = OKX(name="okx", timestamp_unit="ms", day_offset_hours=8)
    d = dt.date(2025, 1, 15)
    check("binance needs 1 file", source_files_for_utc_day(b, d) == [d])
    check("okx needs 2 files (UTC+8 cut)",
          source_files_for_utc_day(o, d) == [d, dt.date(2025, 1, 16)])
    lo, hi = utc_day_bounds_us(d)
    check("utc bounds are exactly 24h", hi - lo == 86_400_000_000)
    check("utc bounds start at midnight",
          dt.datetime.fromtimestamp(lo / 1e6, dt.timezone.utc).hour == 0)
    # The real OKX file dated 2025-01-02 starts at 2025-01-01T16:00Z. Assert that
    # slicing to UTC day 2025-01-02 would discard that leading block.
    okx_first_ts_us = 1735747200437 * 1000
    lo2, _ = utc_day_bounds_us(dt.date(2025, 1, 2))
    check("okx file head falls OUTSIDE its nominal UTC day", okx_first_ts_us < lo2,
          f"{okx_first_ts_us} vs {lo2}")


# ---------------------------------------------------------------- ew-vwap
def test_ew_vwap():
    print("EW-VWAP")
    rng = np.random.default_rng(0)
    n = 5000
    dt_s = np.abs(rng.exponential(0.05, n)); dt_s[0] = 0.0
    price = 100 + np.cumsum(rng.normal(0, 0.01, n))
    qty = np.abs(rng.lognormal(0, 1, n)) + 1e-6
    post, pre = ew_vwap(dt_s, price, qty, 2.0)
    rpost, rpre = _ew_vwap_reference(dt_s, price, qty, 2.0)
    check("matches naive reference (post)", np.allclose(post, rpost, rtol=1e-12))
    check("matches naive reference (pre)", np.allclose(pre, rpre, rtol=1e-12))
    check("pre is lagged post", np.allclose(pre[1:], post[:-1], rtol=1e-12))
    check("first estimate equals first price", post[0] == price[0])

    # A huge gap must reset the estimator to (essentially) the new print.
    dt2 = np.array([0.0, 0.01, 1e6]); p2 = np.array([100.0, 100.0, 200.0]); q2 = np.ones(3)
    post2, _ = ew_vwap(dt2, p2, q2, 2.0)
    check("large gap forgets history", abs(post2[-1] - 200.0) < 1e-9, f"{post2[-1]}")

    # Constant price => estimator is that price regardless of sizes/spacing.
    p3 = np.full(500, 42.0)
    post3, _ = ew_vwap(np.abs(rng.exponential(0.1, 500)), p3, np.abs(rng.lognormal(0, 1, 500)) + 1e-9, 2.0)
    check("constant price is a fixed point", np.allclose(post3, 42.0))

    # Halflife semantics: after exactly one halflife the old level keeps weight 1/2.
    dt4 = np.array([0.0, 2.0]); p4 = np.array([100.0, 200.0]); q4 = np.array([1.0, 1.0])
    post4, _ = ew_vwap(dt4, p4, q4, 2.0)
    check("halflife weights 50/50 at t=halflife", abs(post4[1] - 150.0) < 1e-9, f"{post4[1]}")


# ---------------------------------------------------------------- aggregation
def test_aggregation():
    print("order-event aggregation")
    df = pd.DataFrame({
        # two buy fills in ms 0, one sell fill in ms 0, one buy fill in ms 1
        "ts_us": [10, 500, 700, 1200],
        "price": [100.0, 102.0, 99.0, 101.0],
        "qty": [1.0, 3.0, 2.0, 5.0],
        "aggressor": np.array([0, 0, 1, 0], dtype="int8"),
    })
    ev = _aggregate(df, 1, True)
    check("collapses to 3 order events", len(ev) == 3, f"{len(ev)}")
    check("size-weighted price", abs(ev["price"].iloc[0] - (100 * 1 + 102 * 3) / 4) < 1e-12)
    check("summed qty", ev["qty"].iloc[0] == 4.0)
    check("sweep flag set for multi-fill", ev["action"].iloc[0] == 1)
    check("single fill flagged single", ev["action"].iloc[1] == 0)
    check("opposite side in same ms is a separate event", ev["aggressor"].tolist() == [0, 1, 0])
    check("timestamps on ms grid", ev["ts_ms"].tolist() == [0, 0, 1])
    check("no aggregation when disabled", len(_aggregate(df, 1, False)) == 4)


# ---------------------------------------------------------------- binning
def test_binning():
    print("tokenizer binning")
    x = np.concatenate([np.linspace(-10, 10, 100000), [-1e6, 1e6]])
    spec = {"n_bins": 16, "scheme": "quantile", "two_sided": True,
            "lower_cut": -9.0, "upper_cut": 9.0,
            "interior_cuts": np.percentile(x[(x >= -9) & (x <= 9)],
                                           np.linspace(0, 100, 15)[1:-1]).tolist()}
    idx = TK.apply_edges(x, spec, "dp", 5e-4)
    check("indices within [0, n-1]", idx.min() >= 0 and idx.max() <= 15)
    check("below lower cut -> bin 0", TK.apply_edges(np.array([-1e6]), spec, "dp", 5e-4)[0] == 0)
    check("above upper cut -> bin n-1", TK.apply_edges(np.array([1e6]), spec, "dp", 5e-4)[0] == 15)
    check("interior never lands in reserved bins",
          set(np.unique(TK.apply_edges(np.linspace(-8.9, 8.9, 1000), spec, "dp", 5e-4))).issubset(set(range(1, 15))))
    check("monotone: sorted input gives non-decreasing bins",
          np.all(np.diff(TK.apply_edges(np.sort(x), spec, "dp", 5e-4)) >= 0))

    one = {"n_bins": 16, "scheme": "equal_width_log", "two_sided": False,
           "lower_cut": None, "upper_cut": 9.0,
           "interior_cuts": np.linspace(0.001, 9.0, 16)[1:-1].tolist()}
    check("one-sided: below range -> bin 0",
          TK.apply_edges(np.array([-1e6]), one, "v", 5e-4)[0] == 0)
    check("one-sided: above cut -> bin n-1",
          TK.apply_edges(np.array([1e9]), one, "v", 5e-4)[0] == 15)
    check("dt floored before binning",
          TK.apply_edges(np.array([0.0]), one, "dt", 5e-4)[0] == TK.apply_edges(np.array([5e-4]), one, "dt", 5e-4)[0])


# ---------------------------------------------------------------- composite token
def test_composite():
    print("composite token (METHODS.md §2.1)")
    nb = {"dp": 16, "v": 16, "dt": 16, "side": 2, "action": 2}
    a = np.array([0]); s = np.array([1]); dp = np.array([7]); v = np.array([7]); d = np.array([11])
    # TradeFM §A.4 worked example: i_a=0, i_s=1, i_dp=7, i_v=7, i_dt=11 -> 6011
    check("reproduces TradeFM §A.4 example (6011)",
          TK.composite(a, s, dp, v, d, nb)[0] == 6011, f"{TK.composite(a,s,dp,v,d,nb)[0]}")

    rng = np.random.default_rng(1)
    n = 20000
    A = rng.integers(0, 2, n); S = rng.integers(0, 2, n)
    DP = rng.integers(0, 16, n); V = rng.integers(0, 16, n); DT = rng.integers(0, 16, n)
    tok = TK.composite(A, S, DP, V, DT, nb)
    check("vocabulary bounded by 16384", tok.min() >= 0 and tok.max() < 16384)
    # bijectivity: decode by successive division
    r = tok.copy()
    dec_dt = r % 16; r //= 16
    dec_v = r % 16; r //= 16
    dec_dp = r % 16; r //= 16
    dec_s = r % 2; r //= 2
    dec_a = r
    check("composition is invertible",
          np.array_equal(dec_dt, DT) and np.array_equal(dec_v, V) and
          np.array_equal(dec_dp, DP) and np.array_equal(dec_s, S) and
          np.array_equal(dec_a, A))
    check("distinct tuples give distinct tokens",
          len(np.unique(tok)) == len(np.unique(np.stack([A, S, DP, V, DT]), axis=1).T))


if __name__ == "__main__":
    for fn in [test_timestamp_units, test_day_partitioning, test_ew_vwap,
               test_aggregation, test_binning, test_composite]:
        fn()
    print()
    if FAILS:
        print(f"{len(FAILS)} FAILURES: {FAILS}")
        sys.exit(1)
    print("all tests passed")
