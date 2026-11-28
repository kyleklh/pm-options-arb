"""Build an arbitrage-checked volatility surface from one Deribit snapshot and
read off P(BTC > K) at any time, including between Deribit expiries.

Pipeline
--------
1. prepare_quotes: for every option, compute time to expiry T, log-moneyness
   k = ln(K/F), and the implied vols of the bid and the ask (converted from
   BTC prices to USD first: USD price = BTC price * F, the convention we
   verified against Deribit's own marks).
2. Keep out-of-the-money options only (puts below F, calls above F). They are
   the liquid ones, and in-the-money options carry the same information (by
   put-call parity) with wider spreads.
3. fit_surface: one SVI fit per expiry, weighting each quote by 1 / spread, so
   tight quotes count more.
4. Surface.prob_above(K, when): interpolate total variance in time to the
   exact moment a prediction market resolves, then apply the digital formula.

Interpolating between expiries
------------------------------
Deribit options expire at 08:00 UTC. Polymarket's daily markets resolve at
noon ET (17:00 UTC in winter) and Kalshi's at 5 PM ET (22:00 UTC), so we
almost never have an option expiring at exactly the right time.

Total variance w = sigma^2 T is the natural thing to interpolate: it is the
accumulated uncertainty up to T, it starts at 0 at T = 0, and it must grow
with T (otherwise a shorter option would be worth more than a longer one, a
"calendar arbitrage"). For a target time T* between expiries T1 < T* < T2,
at the same log-moneyness k:

    w(k, T*) = w1(k) + (T* - T1) / (T2 - T1) * (w2(k) - w1(k))

The forward F(T*) is interpolated the same way, linearly in ln F.
Before the first expiry we interpolate from w = 0 at T = 0; after the last
we scale the last smile and flag the result as extrapolated.

This treats every hour as equally volatile. In reality BTC vol is higher
during US trading hours and lower on weekends; that is a known limitation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.integrate import quad

from . import bs
from .probability import prob_above_flat, prob_above_from_w
from .svi import SVI, SVIFit, fit_svi

log = logging.getLogger(__name__)

MIN_POINTS = 6           # fewer usable quotes than this: fall back to mark IV
MIN_T_YEARS = 0.5 / (365 * 24)  # skip expiries less than 30 minutes away
MIN_SPREAD_VOL = 0.005   # floor for 1/spread weights (half a vol point)
DEFAULT_VOL_UNCERTAINTY = 0.01  # 1 vol point, when bid/ask IVs are unavailable


def prepare_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Add T, k, bid/ask/mid implied vols and an `otm` flag to Deribit rows."""
    q = df.copy()
    q["T"] = bs.year_frac(q["quote_time"], q["expiry"])
    q["F"] = q["underlying_price"]
    q["k"] = np.log(q["strike"] / q["F"])
    q["is_call"] = q["option_type"].eq("call")
    q["otm"] = np.where(q["is_call"], q["strike"] >= q["F"], q["strike"] < q["F"])
    for side in ("bid", "ask"):
        usd = q[f"{side}_btc"] * q["F"]  # BTC price -> USD price
        q[f"{side}_iv"] = bs.implied_vols(usd.fillna(0).to_numpy(), q["F"], q["strike"],
                                          q["T"], q["is_call"])
        q.loc[q[f"{side}_btc"].isna() | (q[f"{side}_btc"] <= 0), f"{side}_iv"] = np.nan
    q["mid_iv"] = (q["bid_iv"] + q["ask_iv"]) / 2
    q["spread_iv"] = q["ask_iv"] - q["bid_iv"]
    q["mark_iv"] = q["mark_iv_pct"] / 100
    q["usable"] = (q["otm"] & q["mid_iv"].notna() & (q["spread_iv"] > 0)
                   & (q["T"] > MIN_T_YEARS))
    return q


@dataclass
class Slice:
    """One Deribit expiry: its forward, time, and fitted smile."""

    expiry: pd.Timestamp
    T: float
    F: float
    fit: SVIFit
    iv_source: str           # "mid" (from bid/ask) or "mark" (Deribit's mark IV)
    quotes: pd.DataFrame = field(repr=False)

    @property
    def svi(self) -> SVI:
        return self.fit.params

    @property
    def good(self) -> bool:
        return self.fit.success and self.fit.butterfly_ok and self.fit.lee_ok

    @property
    def half_spread_vol(self) -> float:
        """Typical uncertainty of this expiry's vol level: the median half
        bid-ask spread (in vol) of quotes within 2 standard deviations of the
        money. Falls back to 1 vol point if only mark IVs were available."""
        q = self.quotes
        if self.iv_source != "mid" or "spread_iv" not in q:
            return DEFAULT_VOL_UNCERTAINTY
        sd = float(np.sqrt(self.svi.w(0.0)))
        near = q[np.abs(q["k"]) <= 2 * sd]["spread_iv"]
        if near.empty:
            near = q["spread_iv"]
        return float(near.median() / 2)


def fit_slice(q: pd.DataFrame) -> Slice | None:
    """Fit one expiry. Prefer mid IVs from real bid/ask quotes; if there are
    too few, use Deribit's mark IVs (smooth, but Deribit's model, not trades)."""
    T, F, expiry = float(q["T"].iloc[0]), float(q["F"].iloc[0]), q["expiry"].iloc[0]
    if T <= MIN_T_YEARS:
        return None
    use = q[q["usable"]]
    if len(use) >= MIN_POINTS:
        src = "mid"
        fit = fit_svi(use["k"].to_numpy(), use["mid_iv"].to_numpy(), T,
                      weights=1 / np.maximum(use["spread_iv"].to_numpy(), MIN_SPREAD_VOL),
                      iv_bid=use["bid_iv"].to_numpy(), iv_ask=use["ask_iv"].to_numpy())
    else:
        use = q[q["otm"] & q["mark_iv"].notna()]
        if len(use) < MIN_POINTS:
            return None
        src = "mark"
        fit = fit_svi(use["k"].to_numpy(), use["mark_iv"].to_numpy(), T)
    return Slice(expiry=expiry, T=T, F=F, fit=fit, iv_source=src, quotes=use)


class Surface:
    """All fitted expiries from one snapshot, with time interpolation."""

    def __init__(self, slices: list[Slice], as_of: pd.Timestamp, spot: float | None = None):
        self.all_slices = sorted(slices, key=lambda s: s.T)
        self.slices = [s for s in self.all_slices if s.good]
        dropped = [s.expiry for s in self.all_slices if not s.good]
        if dropped:
            log.warning("Excluding expiries with failed or arbitrageable fits: %s", dropped)
        if not self.slices:
            raise ValueError("No usable expiries in this snapshot")
        self.as_of = as_of
        self.spot = spot
        self._T = np.array([s.T for s in self.slices])
        self._lnF = np.log([s.F for s in self.slices])

    # ----- time and forward -----
    def years_until(self, when) -> np.ndarray:
        when = pd.to_datetime(pd.Series(np.atleast_1d(when)), utc=True)
        return bs.year_frac(self.as_of, when)

    def forward(self, T: float) -> float:
        """Forward price at T: linear in ln F between expiries, anchored at
        spot for T = 0, constant carry rate beyond the last expiry."""
        Ts, lnF = self._T, self._lnF
        if self.spot:
            Ts, lnF = np.r_[0.0, Ts], np.r_[np.log(self.spot), lnF]
        if T <= Ts[-1] or len(Ts) < 2:
            return float(np.exp(np.interp(T, Ts, lnF)))
        rate = (lnF[-1] - lnF[-2]) / (Ts[-1] - Ts[-2])
        return float(np.exp(lnF[-1] + rate * (T - Ts[-1])))

    # ----- total variance at any (k, T) -----
    def total_variance(self, k, T: float):
        """Return (w, dw/dk, info) at log-moneyness k and time T (years)."""
        k = np.asarray(k, float)
        Ts = self._T
        if T <= Ts[0]:
            s = self.slices[0]
            lam = T / s.T
            return lam * s.svi.w(k), lam * s.svi.dw(k), {
                "method": "before_first", "lo": None, "hi": s.expiry}
        if T >= Ts[-1]:
            s = self.slices[-1]
            lam = T / s.T
            method = "at_expiry" if np.isclose(T, s.T) else "extrapolated"
            return lam * s.svi.w(k), lam * s.svi.dw(k), {
                "method": method, "lo": s.expiry, "hi": None}
        i = int(np.searchsorted(Ts, T)) - 1
        lo, hi = self.slices[i], self.slices[i + 1]
        lam = (T - lo.T) / (hi.T - lo.T)
        w = (1 - lam) * lo.svi.w(k) + lam * hi.svi.w(k)
        dw = (1 - lam) * lo.svi.dw(k) + lam * hi.svi.dw(k)
        return w, dw, {"method": "interpolated", "lo": lo.expiry, "hi": hi.expiry}

    # ----- the main output -----
    def prob_above(self, strikes, when) -> pd.DataFrame:
        """P(S_T > K) for each strike at time `when` (a UTC timestamp)."""
        strikes = np.atleast_1d(np.asarray(strikes, float))
        T = float(self.years_until(when)[0])
        if T <= 0:
            raise ValueError(f"{when} is not after the snapshot time {self.as_of}")
        F = self.forward(T)
        k = np.log(strikes / F)
        w, dw, info = self.total_variance(k, T)
        return pd.DataFrame({
            "strike": strikes, "target_time": pd.Timestamp(when), "T_years": T,
            "forward": F, "k": k, "total_var": w, "iv": np.sqrt(w / T),
            "prob_above": prob_above_from_w(k, w, dw),
            "prob_above_flat": prob_above_flat(k, w),
            "interp": info["method"], "expiry_lo": info["lo"], "expiry_hi": info["hi"],
        })

    def vol_uncertainty(self, T: float) -> float:
        """Vol uncertainty at time T: the larger half-spread of the two
        expiries used for interpolation."""
        _, _, info = self.total_variance(np.array([0.0]), T)
        by_exp = {s.expiry: s.half_spread_vol for s in self.slices}
        vals = [by_exp[e] for e in (info["lo"], info["hi"]) if e is not None]
        return max(vals) if vals else DEFAULT_VOL_UNCERTAINTY

    def prob_band(self, strikes, when, vol_shift: float | None = None,
                  strike_shift: float = 0.0) -> pd.DataFrame:
        """A conservative range for P(S_T > K).

        The model probability is not exact. Two main sources of doubt:
        1. Vol level: the options' bid/ask spread means the smile could sit
           anywhere within about +- half a spread (`vol_shift`, in vol units;
           default: measured from the quotes).
        2. Settlement basis: the price the market settles on may differ from
           Deribit's index by some dollars (`strike_shift`), which is the
           same as moving the strike.
        We recompute P for every combination (vol up/down, strike up/down)
        and report the lowest and highest. Moving the whole smile up or down
        by d multiplies its slope too: if w = sigma^2 T, then shifting sigma
        to sigma + d gives w_new = (sigma + d)^2 T and
        w_new' = w' * (sigma + d) / sigma.
        """
        strikes = np.atleast_1d(np.asarray(strikes, float))
        T = float(self.years_until(when)[0])
        F = self.forward(T)
        dv = self.vol_uncertainty(T) if vol_shift is None else vol_shift
        probs = []
        for ks in {-strike_shift, 0.0, strike_shift}:
            k = np.log((strikes + ks) / F)
            w, dw, _ = self.total_variance(k, T)
            sig = np.sqrt(w / T)
            for d in {-dv, 0.0, dv}:
                s_new = np.maximum(sig + d, 1e-4)
                probs.append(prob_above_from_w(k, s_new**2 * T, dw * s_new / sig))
        probs = np.vstack(probs)
        return pd.DataFrame({"strike": strikes, "prob_lo": probs.min(axis=0),
                             "prob_hi": probs.max(axis=0), "vol_shift": dv,
                             "strike_shift": strike_shift})

    # ----- diagnostics -----
    def diagnostics(self) -> pd.DataFrame:
        """One row per expiry: fit quality and arbitrage checks.

        density_integral should be about 1 (total probability) and
        mean_ratio about 1 (E[S_T] / F, the forward is the fair mean).

        We integrate over a very wide range of k with adaptive quadrature.
        A narrow range (say +-12 at-the-money standard deviations) misses
        about 0.1% of probability: the smile's wings rise, so BTC's implied
        distribution has fatter tails than a normal distribution."""
        rows = []
        for s in self.all_slices:
            sd = float(np.sqrt(s.svi.w(0.0)))
            pts = [-3 * sd, -sd, 0.0, sd, 3 * sd]
            mass, _ = quad(s.svi.density, -15, 15, points=pts, limit=500)
            mean, _ = quad(lambda k: np.exp(k) * s.svi.density(k), -15, 15, points=pts, limit=500)
            rows.append({
                "expiry": s.expiry, "days": s.T * 365, "forward": s.F,
                "atm_vol": float(s.svi.implied_vol(0.0, s.T)), "iv_source": s.iv_source,
                "n_quotes": s.fit.n_points, "rmse_vol_pts": 100 * s.fit.rmse_vol,
                "max_err_vol_pts": 100 * s.fit.max_err_vol,
                "pct_in_spread": 100 * s.fit.frac_in_spread,
                "butterfly_ok": s.fit.butterfly_ok, "min_g": s.fit.min_g,
                "lee_ok": s.fit.lee_ok,
                "density_integral": float(mass),
                "mean_ratio": float(mean),
                "fit_stage": s.fit.message.split(":")[0],
                "used": s.good,
            })
        return pd.DataFrame(rows)

    def calendar_check(self, n: int = 201) -> pd.DataFrame:
        """For each pair of neighbouring expiries, check that total variance
        does not decrease with time at any k (no calendar arbitrage)."""
        rows = []
        for a, b in zip(self.slices[:-1], self.slices[1:]):
            sd = np.sqrt(b.svi.w(0.0))
            kk = np.linspace(-3 * sd, 3 * sd, n)
            diff = b.svi.w(kk) - a.svi.w(kk)
            rows.append({"expiry_lo": a.expiry, "expiry_hi": b.expiry,
                         "min_dw": float(diff.min()),
                         "pct_violated": float(100 * np.mean(diff < 0)),
                         "ok": bool(np.all(diff >= -1e-10))})
        return pd.DataFrame(rows)


def fit_surface(deribit: pd.DataFrame) -> Surface:
    """Fit every expiry in one Deribit snapshot (one `snapshot_time`)."""
    if "snapshot_time" in deribit and deribit["snapshot_time"].nunique() > 1:
        raise ValueError("Pass a single snapshot (filter on snapshot_time first)")
    q = prepare_quotes(deribit)
    slices = []
    for _, grp in q.groupby("expiry"):
        s = fit_slice(grp)
        if s is not None:
            slices.append(s)
    as_of = q["quote_time"].max()
    spot = float(deribit["spot_index"].iloc[0]) if "spot_index" in deribit else None
    return Surface(slices, as_of=as_of, spot=spot)
