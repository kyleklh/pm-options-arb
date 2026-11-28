"""SVI: a five-parameter model of the volatility smile for one expiry.

What problem this solves
------------------------
If Black-Scholes were exactly right, every strike would trade at the same
implied volatility. In reality, implied vol varies with strike (the "smile" or
"skew"). Raw market quotes of that smile are noisy: wide bid/ask spreads,
missing quotes, stale prices. To take derivatives of option prices with
respect to strike (which is how we get probabilities) we need a smooth curve,
and we need that curve to not imply impossible prices.

SVI ("stochastic volatility inspired", Gatheral 2004) is the standard choice.
It describes total implied variance w = sigma_imp^2 * T as a function of
log-moneyness k = ln(K / F):

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )

Plain-language meaning of each parameter:
- a:     overall level of variance
- b:     how steep the wings are (how fast vol rises far from the money)
- rho:   tilt, from -1 to 1. Negative rho means puts (low strikes) are more
         expensive than calls: the usual "skew"
- m:     shifts the smile left or right
- sigma: how rounded the bottom of the smile is (small sigma = sharp V)

Far from the money, w(k) becomes a straight line in k with slopes b(1 - rho)
on the left and b(1 + rho) on the right. Roger Lee's moment formula says those
slopes can never exceed 2, otherwise extreme strikes would be mispriced.

No-arbitrage checks
-------------------
"Butterfly arbitrage" means option prices that are not convex in strike. A
butterfly (buy K-h, sell two K, buy K+h) always pays something >= 0, so it
must cost >= 0. That is equivalent to the implied probability density of S_T
being non-negative everywhere. Gatheral and Jacquier (2014) showed that for a
smile w(k) the density is non-negative if and only if

    g(k) = (1 - k w'/(2w))^2 - (w'^2 / 4) (1/w + 1/4) + w''/2  >=  0

for every k. We check g on a wide grid of k and also impose g >= 0 as a
constraint while fitting, so the fitted smile is arbitrage free by design.

The implied density of k = ln(S_T / F) is

    p(k) = g(k) / sqrt(2 pi w(k)) * exp(-d2(k)^2 / 2),   d2 = -k/sqrt(w) - sqrt(w)/2

and it must integrate to 1. We test that.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares, minimize


@dataclass(frozen=True)
class SVI:
    """Raw SVI parameters for one expiry (total variance, not vol)."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    # ----- the curve and its first two derivatives in k -----
    def w(self, k):
        x = np.asarray(k, float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma**2))

    def dw(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma**2))

    def d2w(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * self.sigma**2 / (x * x + self.sigma**2) ** 1.5

    def implied_vol(self, k, T):
        return np.sqrt(np.maximum(self.w(k), 0.0) / T)

    # ----- arbitrage diagnostics -----
    def g(self, k):
        """Butterfly-arbitrage function; must be >= 0 everywhere."""
        k = np.asarray(k, float)
        w, w1, w2 = self.w(k), self.dw(k), self.d2w(k)
        return (1 - k * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2

    def density(self, k):
        """Risk-neutral density of k = ln(S_T/F) implied by this smile."""
        k = np.asarray(k, float)
        w = self.w(k)
        d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
        return self.g(k) / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2**2)

    def min_variance(self) -> float:
        """Lowest point of w(k). Must be >= 0 (variance cannot be negative)."""
        return self.a + self.b * self.sigma * np.sqrt(1 - self.rho**2)

    def wing_slopes(self) -> tuple[float, float]:
        """Asymptotic slopes of w(k); Lee's bound says both must be <= 2."""
        return self.b * (1 - self.rho), self.b * (1 + self.rho)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SVIFit:
    """Result of fitting SVI to one expiry's quotes, with quality checks."""

    params: SVI
    T: float
    n_points: int
    rmse_vol: float          # root mean square error, in vol (0.01 = 1 vol point)
    max_err_vol: float
    frac_in_spread: float    # share of quotes where the fit lies inside bid/ask IV
    min_g: float             # smallest g(k) on the check grid (>= 0 means no butterfly arb)
    butterfly_ok: bool
    lee_ok: bool
    success: bool            # True if every no-arbitrage constraint holds
    message: str             # which stage produced the fit, and optimizer status

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "params"}
        d.update(self.params.to_dict())
        return d


def check_grid(k_data: np.ndarray, scale: float, n: int = 201) -> np.ndarray:
    """Wide grid of log-moneyness for arbitrage checks: the data range plus
    8 at-the-money standard deviations either side."""
    lo = min(np.min(k_data), -8 * scale)
    hi = max(np.max(k_data), 8 * scale)
    return np.linspace(lo, hi, n)


def butterfly_check(params: SVI, k_grid: np.ndarray, tol: float = 1e-9) -> tuple[bool, float]:
    g = params.g(k_grid)
    return bool(np.all(g >= -tol)), float(np.min(g))


def fit_svi(
    k: np.ndarray,
    iv: np.ndarray,
    T: float,
    weights: np.ndarray | None = None,
    iv_bid: np.ndarray | None = None,
    iv_ask: np.ndarray | None = None,
    enforce_no_arb: bool = True,
    init: SVI | None = None,
) -> SVIFit:
    """Fit SVI to implied vols `iv` at log-moneyness `k` for expiry T (years).

    Method:
    1. Rescale k by s = typical at-the-money standard deviation sqrt(w), so
       that the parameters the optimizer sees are all of order 1. Without this,
       an expiry a few hours away (w around 1e-5) and one a year away (w
       around 0.3) would need very different tolerances.
    2. Stage 1 (fast): plain weighted least squares on the implied vol errors
       from a few starting points (the SVI fit has local minima, so one start
       is not enough), with simple bounds but no arbitrage constraints.
    3. Check the stage 1 result: min variance >= 0, Lee wing slopes <= 2, and
       g(k) >= 0 on a wide grid. Real smiles usually pass, and then we are done.
    4. Stage 2 (only if a check fails): SLSQP, an optimizer that accepts
       inequality constraints, starting from the stage 1 answer, with all the
       checks above imposed as constraints. The result is the closest
       arbitrage-free SVI smile to the quotes.

    `weights` are usually 1 / (bid-ask spread in vol), so tight, liquid quotes
    count more than wide ones. `init` is an optional starting guess, for
    example the same expiry's fit from the previous snapshot (much faster).
    """
    k = np.asarray(k, float)
    iv = np.asarray(iv, float)
    wts = np.ones_like(k) if weights is None else np.asarray(weights, float)
    wts = wts / wts.sum()
    w_mkt = iv**2 * T

    s = float(np.sqrt(np.median(w_mkt)))  # ATM standard deviation of ln(S_T)
    y = k / s
    grid = check_grid(k, s)

    def unpack(x) -> SVI:
        a_, b_, rho, m_, sig_ = x
        # Normalized -> actual: w = s^2 * w_norm(k/s)
        return SVI(a=a_ * s * s, b=b_ * s, rho=rho, m=m_ * s, sigma=sig_ * s)

    sqrt_wts = np.sqrt(wts)

    def residuals(x):
        p = unpack(x)
        model_iv = np.sqrt(np.maximum(p.w(k), 1e-16) / T)
        return sqrt_wts * (model_iv - iv)

    def jacobian(x):
        """Exact derivatives of the residuals with respect to the five
        (normalized) parameters. Giving these to the optimizer instead of
        letting it estimate them by finite differences makes the fit several
        times faster. Chain rule: d(iv)/dx = (dw/dx) / (2 iv T)."""
        a_, b_, rho, m_, sig_ = x
        u = y - m_
        R = np.sqrt(u * u + sig_ * sig_)
        w_norm = a_ + b_ * (rho * u + R)
        model_iv = np.sqrt(np.maximum(w_norm * s * s, 1e-16) / T)
        dw = s * s * np.column_stack([
            np.ones_like(y),            # d/da
            rho * u + R,                # d/db
            b_ * u,                     # d/drho
            b_ * (-rho - u / R),        # d/dm
            b_ * sig_ / R,              # d/dsigma
        ])
        return (sqrt_wts / (2 * model_iv * T))[:, None] * dw

    def objective(x):
        return float(np.sum(residuals(x) ** 2))

    def constraints(x):
        p = unpack(x)
        b_left, b_right = p.wing_slopes()
        cons = [x[0] + x[1] * x[4] * np.sqrt(max(1 - x[2] ** 2, 0.0)) - 1e-6,  # min var > 0
                2.0 - b_left, 2.0 - b_right]                                      # Lee
        if enforce_no_arb:
            with np.errstate(all="ignore"):
                g = p.g(grid)
            cons.extend(np.nan_to_num(g, nan=-1.0))                                # butterfly
        return np.array(cons)

    bounds = [(-10, 10), (1e-6, 50), (-0.999, 0.999),
              (float(y.min()) - 5, float(y.max()) + 5), (1e-3, 20)]
    lo_b = np.array([b[0] for b in bounds])
    hi_b = np.array([b[1] for b in bounds])
    y_min_var = float(y[np.argmin(w_mkt)])
    base = float(np.min(w_mkt)) / (s * s)
    starts = [np.array([base * 0.8, b0, r0, y_min_var, sg0])
              for b0, r0, sg0 in [(0.3, -0.3, 1.0), (1.0, 0.0, 0.5), (0.3, 0.3, 1.0), (2.0, -0.6, 2.0)]]
    if init is not None:
        starts.insert(0, np.array([init.a / s**2, init.b / s, init.rho, init.m / s, init.sigma / s]))

    # Stage 1: fast unconstrained (bounded) least squares from each start.
    best_x, best_f = None, np.inf
    for x0 in starts:
        x0 = np.clip(x0, lo_b + 1e-9, hi_b - 1e-9)
        r = least_squares(residuals, x0, jac=jacobian, bounds=(lo_b, hi_b), method="trf",
                          x_scale="jac", max_nfev=2000)
        f = objective(r.x)
        if f < best_f:
            best_x, best_f = r.x, f
    stage = "least_squares"
    message = "unconstrained fit already arbitrage free"

    # Stage 2: only if the unconstrained answer breaks an arbitrage check.
    if np.any(constraints(best_x) < -1e-9):
        res = minimize(objective, best_x, method="SLSQP", bounds=bounds,
                       constraints=[{"type": "ineq", "fun": constraints}],
                       options={"maxiter": 1000, "ftol": 1e-14})
        stage, message = "slsqp", str(res.message)
        best_x = res.x
    feasible = bool(np.all(constraints(best_x) >= -1e-7))
    p = unpack(best_x)

    model_iv = p.implied_vol(k, T)
    err = model_iv - iv
    if iv_bid is not None and iv_ask is not None:
        inside = (model_iv >= np.asarray(iv_bid) - 1e-9) & (model_iv <= np.asarray(iv_ask) + 1e-9)
        frac_in = float(np.mean(inside))
    else:
        frac_in = float("nan")
    bfly_ok, min_g = butterfly_check(p, grid)
    lee_ok = max(p.wing_slopes()) <= 2 + 1e-9
    return SVIFit(params=p, T=T, n_points=len(k),
                  rmse_vol=float(np.sqrt(np.mean(err**2))),
                  max_err_vol=float(np.max(np.abs(err))),
                  frac_in_spread=frac_in, min_g=min_g, butterfly_ok=bfly_ok,
                  lee_ok=lee_ok, success=feasible,
                  message=f"{stage}: {message}")
