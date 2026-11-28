"""Tests for probability extraction and time interpolation.

The most important checks:
- with a flat smile, P(S_T > K) must equal the textbook Black-Scholes
  digital N(d2) exactly;
- with a skewed smile, the analytic formula must agree with -dC/dK computed
  by brute-force finite differences of call prices;
- the implied density must integrate to 1 and have mean F;
- an end-to-end run on synthetic Deribit-style quotes must recover the true
  probabilities.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from pm_options_arb import bs
from pm_options_arb.probability import prob_above_flat, prob_above_from_w
from pm_options_arb.surface import Slice, Surface, fit_surface
from pm_options_arb.svi import SVI, SVIFit

F, T = 60_000.0, 30 / 365
SKEW = SVI(a=0.015, b=0.08, rho=-0.25, m=0.01, sigma=0.12)
AS_OF = pd.Timestamp("2026-11-28 08:00", tz="UTC")


def prob_svi(svi, K, F=F):
    k = np.log(np.asarray(K, float) / F)
    return prob_above_from_w(k, svi.w(k), svi.dw(k))


def call_from_svi(svi, K, T=T, F=F):
    k = np.log(np.asarray(K, float) / F)
    return bs.black_price(F, K, svi.implied_vol(k, T), T, True)


# ---------- single expiry ----------

def test_flat_smile_recovers_black_scholes_digital():
    sigma = 0.55
    flat = SVI(a=sigma**2 * T, b=0.0, rho=0.0, m=0.0, sigma=0.1)  # b = 0: no smile
    K = np.array([40_000, 55_000, 60_000, 65_000, 80_000.0])
    np.testing.assert_allclose(prob_svi(flat, K), bs.digital_call(F, K, sigma, T), atol=1e-12)


def test_skewed_smile_matches_finite_difference_of_calls():
    K = np.linspace(45_000, 80_000, 15)
    h = 0.5
    fd = -(call_from_svi(SKEW, K + h) - call_from_svi(SKEW, K - h)) / (2 * h)
    np.testing.assert_allclose(prob_svi(SKEW, K), fd, atol=1e-6)


def test_skew_correction_direction():
    # Negative skew (rho < 0) means dw/dk < 0 near the money, so the smile
    # correction raises P(S_T > K) above the naive N(d2).
    K = np.array([60_000.0])
    k = np.log(K / F)
    assert SKEW.dw(k)[0] < 0
    assert prob_svi(SKEW, K)[0] > prob_above_flat(k, SKEW.w(k))[0]


def test_density_matches_second_derivative_of_calls():
    # The density of S_T is d2C/dK2 (Breeden-Litzenberger). In k = ln(K/F)
    # terms the density is K * d2C/dK2.
    K, h = np.linspace(48_000, 75_000, 10), 5.0
    d2c = (call_from_svi(SKEW, K + h) - 2 * call_from_svi(SKEW, K) + call_from_svi(SKEW, K - h)) / h**2
    np.testing.assert_allclose(SKEW.density(np.log(K / F)), K * d2c, rtol=1e-3)


def test_probability_is_a_valid_survival_curve():
    K = np.linspace(1_000, 500_000, 2000)
    p = prob_svi(SKEW, K)
    assert np.all(np.diff(p) <= 1e-12)          # never increases with K
    assert p[0] > 0.9999 and p[-1] < 1e-4         # 1 at low strikes, 0 at high
    total, _ = quad(SKEW.density, -6, 6, limit=300)
    assert total == pytest.approx(1.0, abs=1e-6)  # density integrates to 1


# ---------- surface and time interpolation ----------

def make_slice(svi, days, fwd=F):
    Tx = days / 365
    fit = SVIFit(params=svi, T=Tx, n_points=10, rmse_vol=0, max_err_vol=0, frac_in_spread=1,
                 min_g=0.1, butterfly_ok=True, lee_ok=True, success=True, message="test")
    return Slice(expiry=AS_OF + pd.Timedelta(days=days), T=Tx, F=fwd, fit=fit,
                 iv_source="test", quotes=pd.DataFrame())


def scaled(svi, factor):
    """Same smile shape, total variance multiplied by `factor`."""
    return SVI(a=svi.a * factor, b=svi.b * factor, rho=svi.rho, m=svi.m, sigma=svi.sigma)


@pytest.fixture
def surface():
    s1 = make_slice(scaled(SKEW, 1 / 3), 10, 60_000)
    s2 = make_slice(SKEW, 30, 60_300)
    return Surface([s1, s2], as_of=AS_OF, spot=59_900)


def test_prob_at_expiry_equals_slice(surface):
    K = np.array([55_000, 60_000, 66_000.0])
    out = surface.prob_above(K, AS_OF + pd.Timedelta(days=30))
    np.testing.assert_allclose(out.prob_above, prob_svi(SKEW, K, 60_300), atol=1e-10)


def test_total_variance_is_linear_in_time_between_expiries(surface):
    k = np.array([-0.1, 0.0, 0.1])
    w_mid, _, info = surface.total_variance(k, 20 / 365)
    w1, w2 = scaled(SKEW, 1 / 3).w(k), SKEW.w(k)
    np.testing.assert_allclose(w_mid, 0.5 * (w1 + w2))
    assert info["method"] == "interpolated"


def test_forward_interpolation(surface):
    assert surface.forward(0.0) == pytest.approx(59_900)
    f20 = surface.forward(20 / 365)
    assert f20 == pytest.approx(np.sqrt(60_000 * 60_300), rel=1e-9)  # midpoint in ln F


def test_before_first_and_after_last(surface):
    out = surface.prob_above([60_000.0], AS_OF + pd.Timedelta(days=5))
    assert out.interp.iloc[0] == "before_first"
    out = surface.prob_above([60_000.0], AS_OF + pd.Timedelta(days=60))
    assert out.interp.iloc[0] == "extrapolated"


def test_rejects_past_times(surface):
    with pytest.raises(ValueError):
        surface.prob_above([60_000.0], AS_OF - pd.Timedelta(hours=1))


def test_interpolated_probability_moves_smoothly_in_time(surface):
    K = [62_000.0]
    days = np.linspace(10, 30, 21)
    p = [surface.prob_above(K, AS_OF + pd.Timedelta(days=d)).prob_above.iloc[0] for d in days]
    # Out of the money call: more time means more chance to get there.
    assert np.all(np.diff(p) > 0)


# ---------- end to end on synthetic Deribit quotes ----------

def synthetic_deribit(smiles: dict[int, tuple[SVI, float]], spread_vol=0.01):
    """Build a Deribit-shaped snapshot from known smiles: for each expiry
    (days from AS_OF), quote puts and calls on a strike grid with bid/ask
    IVs at true IV -/+ spread_vol / 2, converted to BTC prices."""
    rows = []
    for days, (svi, fwd) in smiles.items():
        Tx = days / 365
        sd = np.sqrt(svi.w(0.0))
        for K in np.round(fwd * np.exp(np.linspace(-3 * sd, 3 * sd, 25)), -2):
            k = np.log(K / fwd)
            iv = float(svi.implied_vol(k, Tx))
            for typ in ("call", "put"):
                is_call = typ == "call"
                px = lambda v: float(bs.black_price(fwd, K, v, Tx, is_call)) / fwd
                rows.append({
                    "instrument": f"X-{days}-{K:.0f}-{typ[0].upper()}", "strike": K,
                    "option_type": typ, "expiry": AS_OF + pd.Timedelta(days=days),
                    "quote_time": AS_OF, "underlying_price": fwd,
                    "bid_btc": px(iv - spread_vol / 2), "ask_btc": px(iv + spread_vol / 2),
                    "mark_iv_pct": 100 * iv, "spot_index": 59_950.0,
                })
    return pd.DataFrame(rows)


def test_end_to_end_recovers_true_probabilities():
    true = {7: (scaled(SKEW, 7 / 30), 60_050.0), 30: (SKEW, 60_300.0)}
    surf = fit_surface(synthetic_deribit(true))
    assert len(surf.slices) == 2
    diag = surf.diagnostics()
    assert diag.butterfly_ok.all()
    assert np.allclose(diag.density_integral, 1, atol=1e-4)
    assert np.allclose(diag.mean_ratio, 1, atol=1e-4)

    K = np.array([52_000, 58_000, 60_000, 62_000, 70_000.0])
    for days, (svi, fwd) in true.items():
        got = surf.prob_above(K, AS_OF + pd.Timedelta(days=days)).prob_above.to_numpy()
        np.testing.assert_allclose(got, prob_svi(svi, K, fwd), atol=2e-3)
