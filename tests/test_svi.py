"""SVI tests: derivatives, arbitrage checks, density, and fit recovery."""

import numpy as np
import pytest
from scipy.integrate import quad

from pm_options_arb.svi import SVI, fit_svi

T = 30 / 365
# A realistic BTC-like smile: about 55% ATM vol, mild put skew.
GOOD = SVI(a=0.015, b=0.08, rho=-0.25, m=0.01, sigma=0.12)
# Axel Vogt's example (Gatheral and Jacquier 2014): a smile that looks fine
# but contains butterfly arbitrage (negative density).
VOGT = SVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)


def test_derivatives_match_finite_differences():
    k, h = np.linspace(-1, 1, 21), 1e-5
    np.testing.assert_allclose(GOOD.dw(k), (GOOD.w(k + h) - GOOD.w(k - h)) / (2 * h), rtol=1e-6)
    np.testing.assert_allclose(GOOD.d2w(k), (GOOD.dw(k + h) - GOOD.dw(k - h)) / (2 * h), rtol=1e-5)


def test_good_smile_is_arbitrage_free():
    k = np.linspace(-3, 3, 601)
    assert np.all(GOOD.g(k) > 0)
    assert GOOD.min_variance() > 0
    assert max(GOOD.wing_slopes()) <= 2


def test_vogt_smile_has_butterfly_arbitrage():
    k = np.linspace(-1.5, 1.5, 601)
    assert VOGT.g(k).min() < 0
    assert VOGT.density(k).min() < 0  # negative "probability": impossible


def test_density_integrates_to_one_and_has_mean_forward():
    # Two checks on the implied distribution of k = ln(S_T/F):
    # 1) total probability is 1
    # 2) E[S_T] = F, i.e. E[exp(k)] = 1 (the forward is the fair expected price)
    total, _ = quad(GOOD.density, -4, 4, limit=200)
    mean, _ = quad(lambda k: np.exp(k) * GOOD.density(k), -4, 4, limit=200)
    assert total == pytest.approx(1.0, abs=1e-6)
    assert mean == pytest.approx(1.0, abs=1e-6)


def test_fit_recovers_known_smile():
    k = np.linspace(-0.35, 0.35, 25)
    iv = GOOD.implied_vol(k, T)
    fit = fit_svi(k, iv, T)
    assert fit.success and fit.butterfly_ok and fit.lee_ok
    # Compare curves, not raw parameters (different parameter sets can give
    # nearly the same curve).
    kk = np.linspace(-0.35, 0.35, 101)
    np.testing.assert_allclose(fit.params.implied_vol(kk, T), GOOD.implied_vol(kk, T), atol=2e-4)


def test_fit_with_noise_stays_close():
    rng = np.random.default_rng(0)
    k = np.linspace(-0.4, 0.4, 30)
    iv = GOOD.implied_vol(k, T) + rng.normal(0, 0.005, k.size)  # half a vol point noise
    fit = fit_svi(k, iv, T, iv_bid=iv - 0.01, iv_ask=iv + 0.01)
    assert fit.butterfly_ok
    assert fit.rmse_vol < 0.007
    assert fit.frac_in_spread > 0.9


def test_fit_removes_arbitrage_from_bad_input():
    # Quotes generated from Vogt's arbitrageable smile: the constrained fit
    # must still return a smile with g >= 0 everywhere.
    Tv = 1.0
    k = np.linspace(-1.2, 1.2, 40)
    iv = VOGT.implied_vol(k, Tv)
    fit = fit_svi(k, iv, Tv)
    assert fit.butterfly_ok and fit.min_g >= -1e-9
    assert fit.rmse_vol < 0.02  # still close to the quotes


def test_fit_short_expiry():
    # A few hours to expiry: total variance is tiny. The internal rescaling
    # should still give a good fit.
    Ts = 4 / (365 * 24)
    true = SVI(a=GOOD.a * Ts / T, b=GOOD.b * np.sqrt(Ts / T), rho=-0.2, m=0.0,
               sigma=GOOD.sigma * np.sqrt(Ts / T))
    s = np.sqrt(true.w(0.0))
    k = np.linspace(-4 * s, 4 * s, 21)
    fit = fit_svi(k, true.implied_vol(k, Ts), Ts)
    assert fit.butterfly_ok
    assert fit.rmse_vol < 1e-3


def test_analytic_jacobian_matches_finite_differences(monkeypatch):
    # Capture the residual and Jacobian functions the fit hands to the optimizer.
    import pm_options_arb.svi as svi_mod
    captured = {}
    real = svi_mod.least_squares

    def spy(fun, x0, jac=None, **kw):
        captured.update(f=fun, j=jac, x=np.array(x0, float))
        return real(fun, x0, jac=jac, **kw)

    monkeypatch.setattr(svi_mod, "least_squares", spy)
    k = np.linspace(-0.3, 0.3, 15)
    fit_svi(k, GOOD.implied_vol(k, T), T)
    f, j = captured["f"], captured["j"]
    x = captured["x"] + np.array([0.01, 0.02, 0.05, 0.1, 0.05])
    h = 1e-7
    num = np.column_stack([(f(x + e) - f(x - e)) / (2 * h) for e in np.eye(5) * h])
    np.testing.assert_allclose(j(x), num, atol=1e-7)
