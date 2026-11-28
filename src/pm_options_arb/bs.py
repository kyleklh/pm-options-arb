"""Black-76: the Black-Scholes formula written in terms of the forward price.

Why the forward version
-----------------------
The classic Black-Scholes formula uses today's spot price S and an interest
rate r. Deribit instead quotes each expiry against a forward (futures) price F,
the price agreed today for delivery of BTC at T. Writing the formula in terms
of F (Fischer Black's 1976 version, "Black-76") removes spot, interest rates
and the crypto "funding" basis from the problem: all of that is already
inside F.

Undiscounted prices (what you would pay at T, not today):

    call(K) = F * N(d1) - K * N(d2)
    put(K)  = K * N(-d2) - F * N(-d1)
    d1 = (ln(F/K) + sigma^2 T / 2) / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)

N is the standard normal cumulative distribution function. To get today's
price, multiply by the discount factor DF = exp(-r T). We use r = 0, which is
also what Deribit uses (we checked: Deribit's BTC mark price equals the
Black-76 USD price with r = 0 divided by F, to within one price tick).

Two quantities you will see everywhere:
- sigma * sqrt(T) is the standard deviation of ln(S_T) over the life of the
  option. Its square, w = sigma^2 T, is called "total implied variance".
- N(d2) is the probability (under the pricing measure) that the call finishes
  in the money, i.e. P(S_T > K), when volatility is the same at every strike.
  With a volatility smile it needs a correction; see probability.py.

Time is measured in years of 365 days (crypto trades every day, so there is
no business-day calendar), matching Deribit.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

YEAR_SECONDS = 365.0 * 24 * 3600


def year_frac(start, end) -> np.ndarray | float:
    """Time from `start` to `end` in years (365 day year). Works on pandas
    Timestamps, Series, or numpy datetime64 arrays."""
    delta = end - start
    if hasattr(delta, "dt"):
        return delta.dt.total_seconds().to_numpy() / YEAR_SECONDS
    if hasattr(delta, "total_seconds"):
        return delta.total_seconds() / YEAR_SECONDS
    return np.asarray(delta, dtype="timedelta64[ns]").astype(float) / 1e9 / YEAR_SECONDS


def d1_d2(F, K, sigma, T):
    F, K, sigma, T = map(np.asarray, (F, K, sigma, T))
    sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    return d1, d1 - sd


def black_price(F, K, sigma, T, is_call=True, df=1.0):
    """Black-76 option price. `df` is the discount factor exp(-rT)."""
    d1, d2 = d1_d2(F, K, sigma, T)
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    put = K * norm.cdf(-d2) - F * norm.cdf(-d1)
    return df * np.where(is_call, call, put)


def black_vega(F, K, sigma, T, df=1.0):
    """Sensitivity of the price to sigma: dPrice/dsigma = F phi(d1) sqrt(T).
    phi is the standard normal density. Same for calls and puts."""
    d1, _ = d1_d2(F, K, sigma, T)
    return df * np.asarray(F) * norm.pdf(d1) * np.sqrt(T)


def digital_call(F, K, sigma, T, df=1.0):
    """Price of a contract paying 1 if S_T > K, when vol is flat across
    strikes: df * N(d2). With a smile, use probability.prob_above instead."""
    _, d2 = d1_d2(F, K, sigma, T)
    return df * norm.cdf(d2)


def implied_vol(price, F, K, T, is_call=True, df=1.0, lo=1e-4, hi=10.0):
    """Find sigma such that black_price(F, K, sigma, T) == price.

    Uses Brent's method, a bracketing root finder: it only needs the price to
    be between the prices at sigma=lo and sigma=hi, and always converges.
    Returns NaN when no such sigma exists, for example a price below the
    option's intrinsic value (which would be an arbitrage).
    """
    price = float(price)
    if not np.isfinite(price) or price <= 0 or T <= 0:
        return np.nan
    intrinsic = df * max((F - K) if is_call else (K - F), 0.0)
    upper = df * (F if is_call else K)  # a call is never worth more than F
    if price <= intrinsic or price >= upper:
        return np.nan

    def f(s):
        return float(black_price(F, K, s, T, is_call, df)) - price

    try:
        if f(lo) > 0 or f(hi) < 0:
            return np.nan
        return brentq(f, lo, hi, xtol=1e-8, maxiter=200)
    except ValueError:
        return np.nan


def implied_vols(prices, F, K, T, is_call, df=1.0) -> np.ndarray:
    """Vectorized wrapper around implied_vol (loops, but fast enough: a few
    thousand options take well under a second)."""
    b = np.broadcast_arrays(np.asarray(prices, float), np.asarray(F, float),
                            np.asarray(K, float), np.asarray(T, float),
                            np.asarray(is_call, bool))
    return np.array([implied_vol(p, f, k, t, c, df) for p, f, k, t, c in zip(*b)])
