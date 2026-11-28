"""Tests for fees, edges, basis conversion and the comparison pipeline."""

import numpy as np
import pandas as pd
import pytest

from pm_options_arb import compare
from pm_options_arb.fetch_spot import basis_ratios
from pm_options_arb.probability import prob_above_from_w
from pm_options_arb.surface import fit_surface
from pm_options_arb.svi import SVI
from synthetic import AS_OF, synthetic_deribit

SKEW = SVI(a=0.015, b=0.08, rho=-0.25, m=0.01, sigma=0.12)  # 30 day smile


# ---------- fees ----------

def test_polymarket_fee_matches_docs_example():
    # docs.polymarket.com: 100 shares at p = 0.50 with rate 0.05 costs $1.25.
    assert 100 * compare.polymarket_fee(0.5, 0.05) == pytest.approx(1.25)
    assert compare.polymarket_fee(0.5, 0.01) == pytest.approx(0.0025)


def test_kalshi_fee_quadratic():
    assert compare.kalshi_fee(0.5) == pytest.approx(0.07 * 0.25)
    assert compare.kalshi_fee(0.1, multiplier=2) == pytest.approx(2 * 0.07 * 0.09)


def test_fee_symmetric_in_yes_and_no():
    # Selling YES at b = buying NO at 1 - b: the fee must be the same.
    for p in (0.05, 0.3, 0.77):
        assert compare.kalshi_fee(p) == pytest.approx(compare.kalshi_fee(1 - p))
        assert compare.polymarket_fee(p, 0.01) == pytest.approx(compare.polymarket_fee(1 - p, 0.01))


# ---------- edges ----------

def make_rows(**overrides):
    base = {"venue": "kalshi", "yes_bid": 0.40, "yes_ask": 0.42, "model_p": 0.50,
            "model_p_lo": 0.48, "model_p_hi": 0.52, "fee_multiplier": 1.0,
            "yes_bid_size": 100.0, "yes_ask_size": 50.0}
    base.update(overrides)
    return pd.DataFrame([base])


def test_buy_edge_after_fee():
    r = compare.add_edges(make_rows()).iloc[0]
    fee = 0.07 * 0.42 * 0.58
    assert r.edge_buy == pytest.approx(0.50 - 0.42 - fee)
    assert r.edge_sell == pytest.approx(0.40 - 0.50 - 0.07 * 0.40 * 0.60)
    assert r.best_side == "buy_yes" and r.survives
    assert r.size_at_best == 50  # we would lift the ask
    # Conservative edge uses the low end of the model band for a buy.
    assert r.best_edge_cons == pytest.approx(0.48 - 0.42 - fee)


def test_sell_edge_when_market_too_high():
    r = compare.add_edges(make_rows(yes_bid=0.60, yes_ask=0.62)).iloc[0]
    assert r.best_side == "sell_yes"
    assert r.best_edge == pytest.approx(0.60 - 0.50 - 0.07 * 0.6 * 0.4)
    assert r.best_edge_cons == pytest.approx(0.60 - 0.52 - 0.07 * 0.6 * 0.4)


def test_no_edge_inside_spread():
    r = compare.add_edges(make_rows(yes_bid=0.49, yes_ask=0.51)).iloc[0]
    assert not r.survives and r.best_edge < 0


def test_polymarket_fees_disabled():
    rows = make_rows(venue="polymarket", fee_rate=0.01, fees_enabled=False, fee_exponent=1.0)
    r = compare.add_edges(rows).iloc[0]
    assert r.fee_buy == 0 and r.edge_buy == pytest.approx(0.08)


# ---------- basis ----------

def test_basis_ratios_measured_and_fallback():
    spot = pd.DataFrame({"source": ["deribit_btc_usd", "binance_btc_usdt", "coinbase_btc_usd", "kraken_btc_usd"],
                         "price": [59_740.0, 59_800.0, 59_730.0, 59_750.0]})
    r = basis_ratios(spot)
    assert r["polymarket"] == (pytest.approx(59_740 / 59_800), "measured")
    assert r["kalshi"] == (pytest.approx(1.0), "measured")
    assert basis_ratios(None)["polymarket"] == (0.999, "assumed")


# ---------- model band ----------

@pytest.fixture(scope="module")
def surface():
    true = {7: (SVI(SKEW.a * 7 / 30, SKEW.b * 7 / 30, SKEW.rho, SKEW.m, SKEW.sigma), 60_050.0),
            30: (SKEW, 60_300.0)}
    return fit_surface(synthetic_deribit(true))


def test_band_contains_point_estimate_and_widens(surface):
    when = AS_OF + pd.Timedelta(days=20)
    K = np.array([55_000, 60_000, 66_000.0])
    p = surface.prob_above(K, when)["prob_above"].to_numpy()
    narrow = surface.prob_band(K, when, vol_shift=0.005, strike_shift=0)
    wide = surface.prob_band(K, when, vol_shift=0.02, strike_shift=100)
    assert np.all(narrow.prob_lo <= p) and np.all(p <= narrow.prob_hi)
    assert np.all(wide.prob_lo <= narrow.prob_lo) and np.all(wide.prob_hi >= narrow.prob_hi)


def test_vol_uncertainty_is_half_the_quoted_spread(surface):
    # synthetic quotes have a 1 vol point bid-ask spread everywhere
    assert surface.vol_uncertainty(20 / 365) == pytest.approx(0.005, abs=5e-4)


# ---------- end to end ----------

def test_compare_snapshot_end_to_end():
    true = {30: (SKEW, 60_300.0)}
    deribit = synthetic_deribit(true)
    deribit["snapshot_time"] = AS_OF
    when = AS_OF + pd.Timedelta(days=30)
    K = np.array([56_000.0, 60_000.0, 64_000.0])
    k = np.log(K / 60_300)
    p_true = prob_above_from_w(k, SKEW.w(k), SKEW.dw(k))
    # Kalshi quotes 5 cents too low on the first strike, fair on the others.
    mkts = pd.DataFrame({
        "venue": "kalshi", "event_id": "E", "market_id": ["a", "b", "c"], "question": "",
        "strike": K, "resolution_time": when, "settlement_source": "x",
        "yes_bid": np.round(p_true - [0.06, 0.005, 0.005], 2),
        "yes_ask": np.round(p_true - [0.05, -0.005, -0.005], 2),
        "yes_bid_size": 10.0, "yes_ask_size": 10.0, "last_price": np.nan,
        "snapshot_time": AS_OF, "fee_multiplier": 1.0})
    out = compare.compare_snapshot(deribit, mkts, spot_snap=None)
    np.testing.assert_allclose(out["model_p"], p_true, atol=3e-3)
    assert out.loc[0, "best_side"] == "buy_yes" and out.loc[0, "survives_cons"]
    assert not out.loc[1:, "survives"].any()


# Kalshi fee schedule PDF (effective 2026-07-07), General Trading Fees Table:
# price of 1 contract -> fee for 100 contracts, in dollars.
KALSHI_TABLE_100 = {0.01: 0.07, 0.05: 0.34, 0.10: 0.63, 0.15: 0.90, 0.20: 1.12, 0.25: 1.32,
                    0.30: 1.47, 0.35: 1.60, 0.40: 1.68, 0.45: 1.74, 0.50: 1.75, 0.55: 1.74,
                    0.60: 1.68, 0.65: 1.60, 0.70: 1.47, 0.75: 1.32, 0.80: 1.12, 0.85: 0.90,
                    0.90: 0.63, 0.95: 0.34, 0.99: 0.07}


@pytest.mark.parametrize("price,expected", KALSHI_TABLE_100.items())
def test_kalshi_fee_reproduces_official_table(price, expected):
    # The table shows the fee for 100 contracts rounded up to the cent.
    fee_100 = 100 * compare.kalshi_fee(price)
    assert np.ceil(round(fee_100 * 100, 6)) / 100 == pytest.approx(expected)
