"""Tests for the historical pieces: ticker times, the trade-based surface,
calibration statistics, and the backtest profit and loss arithmetic."""

import numpy as np
import pandas as pd
import pytest

from pm_options_arb import backtest as B
from pm_options_arb import bs
from pm_options_arb.hist_surface import basis_rate, surface_from_trades
from pm_options_arb.history import ticker_time, value_at
from pm_options_arb.probability import prob_above_from_w
from pm_options_arb.svi import SVI

T0 = pd.Timestamp("2026-03-10 16:00", tz="UTC")


# ---------- history helpers ----------

@pytest.mark.parametrize("ticker,expected", [
    ("KXBTCD-26NOV2817", "2026-11-28 22:00"),   # winter: 5 PM ET = 22:00 UTC
    ("KXBTCD-26JUL1517", "2026-07-15 21:00"),   # summer: 5 PM ET = 21:00 UTC
    ("BTCD-24JUN1017", "2024-06-10 21:00"),     # older ticker format
])
def test_ticker_time(ticker, expected):
    assert ticker_time(ticker) == pd.Timestamp(expected, tz="UTC")


def test_value_at_uses_only_past_and_recent_data():
    s = pd.DataFrame({"time": pd.to_datetime(["2026-03-10 10:00", "2026-03-10 15:00", "2026-03-10 17:00"], utc=True),
                      "price": [0.1, 0.2, 0.9]})
    assert value_at(s, T0, "price") == 0.2                      # never the 17:00 value
    assert np.isnan(value_at(s, T0, "price", max_age_h=0.5))    # 15:00 is too old


# ---------- surface from trades ----------

def test_basis_rate_from_dated_futures():
    fut = pd.DataFrame({"instrument_name": ["BTC-PERPETUAL", "BTC-27MAR26"],
                        "price": [70_010.0, 70_000 * np.exp(0.05 * 16.67 / 365)],
                        "index_price": [70_000.0, 70_000.0]})
    assert basis_rate(fut, T0) == pytest.approx(0.05, abs=0.002)
    assert basis_rate(fut.iloc[:1], T0) == 0.0  # perpetual only: no term information


def synthetic_trades(svi_by_days: dict, spot=70_000.0, rate=0.04, n_per_strike=3):
    """Option trades whose mark prices come from known smiles."""
    rows = []
    for days, svi in svi_by_days.items():
        expiry = (T0 + pd.Timedelta(days=days)).floor("D") + pd.Timedelta(hours=8)
        T = bs.year_frac(T0, expiry)
        F = spot * np.exp(rate * T)
        sd = np.sqrt(svi.w(0.0))
        for K in np.round(F * np.exp(np.linspace(-2.5 * sd, 2.5 * sd, 15)), -2):
            k = np.log(K / F)
            is_call = K >= F
            mark = float(bs.black_price(F, K, svi.implied_vol(k, T), T, is_call)) / F
            for j in range(n_per_strike):
                rows.append({"time": T0 - pd.Timedelta(minutes=10 + j), "expiry": expiry, "strike": K,
                             "is_call": is_call, "iv": 100 * float(svi.implied_vol(k, T)) + 2,
                             "index_price": spot, "mark_price": mark,
                             "instrument_name": f"BTC-X-{K:.0f}-{'C' if is_call else 'P'}"})
    return pd.DataFrame(rows), expiry


def test_surface_from_trades_recovers_probabilities():
    base = SVI(a=0.002, b=0.02, rho=-0.3, m=0.0, sigma=0.08)  # about 1 week of variance
    smiles = {2: SVI(base.a * 2 / 7, base.b * 2 / 7, base.rho, base.m, base.sigma),
              4: SVI(base.a * 4 / 7, base.b * 4 / 7, base.rho, base.m, base.sigma), 7: base}
    trades, _ = synthetic_trades(smiles)
    fut = pd.DataFrame({"instrument_name": ["BTC-27MAR26"], "price": [70_000 * np.exp(0.04 * 16.67 / 365)],
                        "index_price": [70_000.0]})
    surf = surface_from_trades(trades, fut, T0, iv_source="mark")
    assert surf is not None and len(surf.slices) == 3
    # Probability at the 4-day expiry: compare with the true smile.
    exp4 = surf.slices[1].expiry
    T = bs.year_frac(T0, exp4)
    F = 70_000 * np.exp(0.04 * T)
    K = np.array([66_000.0, 70_000.0, 74_000.0])
    k = np.log(K / F)
    sv = smiles[4]
    true = prob_above_from_w(k, sv.w(k), sv.dw(k))
    got = surf.prob_above(K, exp4)["prob_above"].to_numpy()
    np.testing.assert_allclose(got, true, atol=0.01)
    # The trade IVs were 2 points too high; using the marks must avoid that bias.
    surf_tr = surface_from_trades(trades, fut, T0, iv_source="trade")
    atm_mark = surf.slices[1].svi.implied_vol(0.0, T)
    atm_trade = surf_tr.slices[1].svi.implied_vol(0.0, T)
    assert atm_trade - atm_mark == pytest.approx(0.02, abs=0.005)


# ---------- calibration ----------

def test_brier_and_slope():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 20_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert B.brier(np.full(10, 0.5), np.ones(10)) == 0.25
    a, b = B.calibration_slope(p, y)
    assert b == pytest.approx(1.0, abs=0.06) and a == pytest.approx(0.0, abs=0.06)
    # Prices squeezed toward 0.5 (a longshot-bias market): slope above 1.
    squeezed = 0.5 + 0.6 * (p - 0.5)
    assert B.calibration_slope(squeezed, y)[1] > 1.3


# ---------- strategy arithmetic ----------

def make_ds(rows):
    base = {"venue": "kalshi", "horizon_h": 24, "price": np.nan, "fee_rate": np.nan, "fees_enabled": np.nan,
            "resolution_date": pd.Timestamp("2026-03-10", tz="UTC"), "sample": "in_sample"}
    df = pd.DataFrame([{**base, **r} for r in rows])
    for b in B.BUFFERS_USD:
        df[f"p_lo_b{b:g}"] = df["model_p"] - 0.01
        df[f"p_hi_b{b:g}"] = df["model_p"] + 0.01
    return df


def test_simulate_buy_and_sell_pnl():
    ds = make_ds([
        {"yes_bid": 0.40, "yes_ask": 0.42, "model_p": 0.50, "outcome": 1},   # buy YES, wins
        {"yes_bid": 0.60, "yes_ask": 0.62, "model_p": 0.50, "outcome": 1},   # sell YES, loses
        {"yes_bid": 0.49, "yes_ask": 0.51, "model_p": 0.50, "outcome": 0},   # no edge: no trade
    ])
    t = B.simulate(ds, "kalshi", 24, threshold=0.01, buffer=25.0)
    assert len(t) == 2
    buy, sell = t.iloc[0], t.iloc[1]
    fee_buy = 0.07 * 0.42 * 0.58
    fee_sell = 0.07 * 0.60 * 0.40
    assert buy.side == "buy_yes" and buy.pnl == pytest.approx(1 - 0.42 - fee_buy)
    assert buy.edge == pytest.approx(0.49 - 0.42 - fee_buy)
    assert sell.side == "sell_yes" and sell.pnl == pytest.approx(0.60 - 1 - fee_sell)


def test_naive_longshot_benchmark_sells_only_long_shots():
    ds = make_ds([
        {"yes_bid": 0.09, "yes_ask": 0.11, "model_p": 0.50, "outcome": 0},   # long shot, sold, wins
        {"yes_bid": 0.14, "yes_ask": 0.16, "model_p": 0.50, "outcome": 1},   # long shot, sold, loses
        {"yes_bid": 0.49, "yes_ask": 0.51, "model_p": 0.50, "outcome": 0},   # not a long shot
    ])
    t = B.naive_longshot(ds, "kalshi", 24)
    assert len(t) == 2 and (t["side"] == "sell_yes").all()
    assert t.iloc[0].pnl == pytest.approx(0.09 - 0.07 * 0.09 * 0.91)
    assert t.iloc[1].pnl == pytest.approx(0.14 - 1 - 0.07 * 0.14 * 0.86)


def test_split_by_longshot_labels_overlap():
    t = pd.DataFrame({"side": ["sell_yes", "sell_yes", "buy_yes"], "mid": [0.10, 0.40, 0.10]})
    assert list(B.split_by_longshot(t)["longshot_overlap"]) == [True, False, False]


def test_simulate_maker_fills_only_when_traded_through():
    ds = make_ds([
        # model 0.30 (band 0.29 to 0.31), ask 0.40: post a sell at 0.40
        {"yes_bid": 0.38, "yes_ask": 0.40, "model_p": 0.30, "outcome": 0,
         "trade_high_after": 0.42, "trade_low_after": 0.37},                 # traded through: filled
        {"yes_bid": 0.38, "yes_ask": 0.40, "model_p": 0.30, "outcome": 0,
         "trade_high_after": 0.40, "trade_low_after": 0.37},                 # only touched: not filled
        # model 0.60, bid 0.50: post a buy at 0.50
        {"yes_bid": 0.50, "yes_ask": 0.52, "model_p": 0.60, "outcome": 1,
         "trade_high_after": 0.55, "trade_low_after": 0.48},                 # filled
        {"yes_bid": 0.49, "yes_ask": 0.51, "model_p": 0.50, "outcome": 1,
         "trade_high_after": 0.60, "trade_low_after": 0.40},                 # no edge: not posted
    ])
    t = B.simulate_maker(ds, 24, threshold=0.02, buffer=25.0)
    assert len(t) == 3
    assert list(t["filled"]) == [True, False, True]
    assert list(t["side"]) == ["sell_yes", "sell_yes", "buy_yes"]
    assert t.iloc[0].pnl == pytest.approx(0.40)          # sold at 0.40, NO won, no maker fee
    assert t.iloc[2].pnl == pytest.approx(1 - 0.50)
    assert t.iloc[0].edge == pytest.approx(0.40 - 0.31)


def test_polymarket_spread_assumption_and_wide_books():
    ds = make_ds([{"venue": "polymarket", "price": 0.40, "yes_bid": np.nan, "yes_ask": np.nan,
                   "model_p": 0.50, "outcome": 1, "fee_rate": 0.01, "fees_enabled": True},
                  {"yes_bid": 0.01, "yes_ask": 0.99, "model_p": 0.50, "outcome": 1}])
    q = B.with_quotes(ds, half_spread=0.01)
    assert len(q) == 1  # the 0.01 / 0.99 Kalshi book is dropped
    assert q.iloc[0].yes_bid == pytest.approx(0.39) and q.iloc[0].yes_ask == pytest.approx(0.41)


def test_metrics_and_choice():
    days = pd.date_range("2026-01-01", periods=30, tz="UTC")
    t = pd.DataFrame({"resolution_date": np.repeat(days, 2), "pnl": np.tile([0.05, -0.02], 30),
                      "edge": 0.02, "capital": 0.5})
    m = B.metrics(t)
    assert m["trades"] == 60 and m["days"] == 30 and m["win_rate"] == 0.5
    assert m["total_pnl_usd"] == pytest.approx(0.9)
    grid = pd.DataFrame([
        {"venue": "kalshi", "horizon_h": 24, "trades": 500, "days": 100, "daily_t_stat": 1.0},
        {"venue": "kalshi", "horizon_h": 6, "trades": 10, "days": 5, "daily_t_stat": 9.0},   # too few trades
        {"venue": "kalshi", "horizon_h": 6, "trades": 300, "days": 80, "daily_t_stat": 2.5},
        {"venue": "kalshi", "horizon_h": 3, "trades": 300, "days": 80, "daily_t_stat": 4.0},  # not pre-declared
    ])
    assert B.choose(grid)["daily_t_stat"].iloc[0] == 2.5
