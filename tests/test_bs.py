"""Black-76 sanity tests: textbook identities the formulas must satisfy."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from pm_options_arb import bs

F, T = 60_000.0, 30 / 365


def test_put_call_parity():
    # call - put = DF * (F - K) for any K and sigma (no model needed).
    K = np.array([40_000, 55_000, 60_000, 65_000, 90_000.0])
    for sigma in (0.2, 0.6, 1.5):
        c = bs.black_price(F, K, sigma, T, True, df=0.99)
        p = bs.black_price(F, K, sigma, T, False, df=0.99)
        np.testing.assert_allclose(c - p, 0.99 * (F - K), rtol=1e-10, atol=1e-8)


def test_atm_call_approximation():
    # At the money (K = F), call is about 0.4 * F * sigma * sqrt(T).
    c = bs.black_price(F, F, 0.5, T)
    assert c == pytest.approx(0.3989 * F * 0.5 * np.sqrt(T), rel=0.01)


def test_digital_is_minus_dcall_dk_for_flat_vol():
    # Key identity of this project: P(S_T > K) = -dC/dK (r = 0).
    K, h, sigma = 62_000.0, 1.0, 0.55
    dcdk = (bs.black_price(F, K + h, sigma, T) - bs.black_price(F, K - h, sigma, T)) / (2 * h)
    assert -dcdk == pytest.approx(float(bs.digital_call(F, K, sigma, T)), abs=1e-7)


def test_vega_matches_finite_difference():
    K, s, h = 58_000.0, 0.6, 1e-5
    fd = (bs.black_price(F, K, s + h, T) - bs.black_price(F, K, s - h, T)) / (2 * h)
    assert float(bs.black_vega(F, K, s, T)) == pytest.approx(float(fd), rel=1e-6)


@pytest.mark.parametrize("K,is_call", [(50_000, False), (60_000, True), (75_000, True), (45_000, True)])
@pytest.mark.parametrize("sigma", [0.15, 0.55, 2.0])
def test_implied_vol_round_trip(K, is_call, sigma):
    price = float(bs.black_price(F, K, sigma, T, is_call))
    intrinsic = max((F - K) if is_call else (K - F), 0.0)
    if price - intrinsic < 1e-4:
        # Deep in the money with low vol: the option is worth its intrinsic
        # value to many decimals, so there is no time value to invert. This
        # is why the smile fit uses out-of-the-money options only.
        pytest.skip("no measurable time value")
    assert bs.implied_vol(price, F, K, T, is_call) == pytest.approx(sigma, abs=1e-6)


def test_implied_vol_rejects_impossible_prices():
    assert np.isnan(bs.implied_vol(0.0, F, 60_000, T))
    # A call priced below intrinsic value (F - K) has no implied vol.
    assert np.isnan(bs.implied_vol(4_000, F, 55_000, T, True))
    assert np.isnan(bs.implied_vol(F + 1, F, 55_000, T, True))


def test_vectorized_implied_vols_match_scalar():
    rng = np.random.default_rng(1)
    K = rng.uniform(30_000, 120_000, 300)
    sig = rng.uniform(0.1, 2.0, 300)
    Tv = rng.uniform(1 / 365, 1.0, 300)
    is_call = K >= F  # out of the money side
    prices = bs.black_price(F, K, sig, Tv, is_call)
    prices[:5] = [0.0, -1.0, np.nan, 1e12, 1e-300]  # impossible or degenerate
    vec = bs.implied_vols(prices, F, K, Tv, is_call)
    scal = np.array([bs.implied_vol(p, F, k, t, c) for p, k, t, c in zip(prices, K, Tv, is_call)])
    np.testing.assert_allclose(vec, scal, atol=1e-7, equal_nan=True)
    np.testing.assert_allclose(vec[5:], sig[5:], atol=1e-6)


def test_year_frac():
    a = pd.Timestamp("2026-11-28 08:00", tz="UTC")
    assert bs.year_frac(a, a + pd.Timedelta(days=365)) == pytest.approx(1.0)
    s = pd.Series([a + pd.Timedelta(days=73)])
    assert bs.year_frac(a, s)[0] == pytest.approx(0.2)


def test_digital_equals_n_d2():
    K, s = 61_000.0, 0.5
    d2 = (np.log(F / K) - 0.5 * s * s * T) / (s * np.sqrt(T))
    assert float(bs.digital_call(F, K, s, T)) == pytest.approx(norm.cdf(d2))
