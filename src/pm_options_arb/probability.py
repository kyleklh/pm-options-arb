"""From a volatility smile to the probability that BTC ends above a strike.

The core identity
-----------------
A call with strike K pays max(S_T - K, 0). Compare two calls with strikes K
and K + h. The difference in payoff is h when S_T > K + h, between 0 and h
when S_T is in between, and 0 when S_T < K. Divide by h and let h shrink: the
payoff becomes "1 if S_T > K, else 0", a digital (binary) option. So

    digital price  =  -dC/dK      (C = today's call price)

and since a digital's price today is DF * P(S_T > K), with DF = exp(-r T):

    P(S_T > K)  =  -exp(r T) dC/dK.

With r = 0 the discount factor is 1 and drops out. (This P is the
"risk-neutral" probability: the one that prices options. It is not the same as
the real-world probability; the difference is a risk premium. That gap is part
of what this project measures.)

Why the smile matters
---------------------
If implied vol were the same at every strike, -dC/dK would just be N(d2), the
textbook Black-Scholes digital. With a smile, sigma itself changes with K, so
the chain rule adds a term:

    dC/dK = dBlack/dK (holding sigma fixed) + dBlack/dsigma * dsigma/dK
          = -N(d2)                          + vega * dsigma/dK

so P(S_T > K) = N(d2) - vega * dsigma/dK.

With negative skew (vol higher at low strikes, dsigma/dK < 0) this makes the
probability of finishing above K larger than N(d2) suggests.

In SVI coordinates (total variance w as a function of k = ln(K/F)) the same
formula becomes, after a few lines of algebra (vega = K phi(d2) sqrt(T) and
dsigma/dK = w'(k) / (2 K sqrt(w T))):

    P(S_T > K) = N(d2) - phi(d2) * w'(k) / (2 sqrt(w)),
    d2 = -k / sqrt(w) - sqrt(w) / 2

N is the normal CDF and phi the normal density. Everything comes from the
fitted smile, never from raw noisy quotes, so the derivative is smooth.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def prob_above_from_w(k, w, dw):
    """P(S_T > K) given log-moneyness k = ln(K/F), total variance w(k) and its
    slope w'(k). Vectorized."""
    k, w, dw = (np.asarray(x, float) for x in (k, w, dw))
    sw = np.sqrt(w)
    d2 = -k / sw - sw / 2
    p = norm.cdf(d2) - norm.pdf(d2) * dw / (2 * sw)
    return np.clip(p, 0.0, 1.0)


def prob_above_flat(k, w):
    """N(d2) only: what you would get by ignoring the smile's slope. Useful to
    see how much the skew correction matters."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    sw = np.sqrt(w)
    return norm.cdf(-k / sw - sw / 2)
