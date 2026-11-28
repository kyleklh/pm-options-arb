"""Rebuild a past Deribit volatility surface from trades.

The live pipeline fits the smile to bid/ask quotes. Deribit does not publish
past quotes for free, but every past trade comes with the implied vol it
traded at and the BTC index at that moment. So for a moment t in the past:

1. Take all option trades in the four hours before t.
2. Estimate the forward for each expiry. Futures trade at a small premium to
   the index (the "basis", annualized maybe 3 to 10%). From dated futures
   traded just before t we estimate that annual rate r_b, then
   F(T) = index * exp(r_b * T).
3. Give each trade its own log-moneyness k = ln(K / F) using the index at
   the time of that trade. BTC moves during the window, so this keeps each
   trade's IV attached to the right moneyness.
4. Turn each trade into an implied vol. Every trade record carries Deribit's
   mark price for that option at that moment: Deribit's own fair value,
   close to the mid quote. We convert the mark (BTC price times F, as in the
   live pipeline) back into an implied vol. This is much less noisy than the
   IV of the trade itself, which happened at either the bid or the ask
   (`iv_source="trade"` uses that instead, for comparison).
5. Keep out-of-the-money options, take the median IV per (expiry, strike),
   and fit SVI per expiry, weighting strikes by how many trades they had.
6. Wrap the fits in the same Surface class the live pipeline uses, anchored
   at the index at time t.

Only expiries that actually traded can be fitted. On quiet days (weekend
nights) that may be just the next two or three days, so callers must not
extrapolate past the last fitted expiry. The model uncertainty band uses 1 vol
point (the default when no bid/ask is available) instead of a measured
half-spread.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import bs
from .surface import MIN_POINTS, Slice, Surface
from .svi import fit_svi

log = logging.getLogger(__name__)

MIN_TRADES_PER_EXPIRY = 8


def basis_rate(futures: pd.DataFrame, t: pd.Timestamp) -> float:
    """Annualized futures basis from dated futures traded just before t:
    r_b = ln(F / index) / T, median over futures at least 2 days from expiry.
    Returns 0 if there is nothing usable."""
    if futures.empty:
        return 0.0
    f = futures[~futures["instrument_name"].str.contains("PERPETUAL")].copy()
    if f.empty:
        return 0.0
    exp = pd.to_datetime(f["instrument_name"].str.split("-").str[1], format="%d%b%y", utc=True)
    f["T"] = bs.year_frac(t, exp + pd.Timedelta(hours=8))
    f = f[f["T"] > 2 / 365]
    if f.empty:
        return 0.0
    rates = np.log(f["price"] / f["index_price"]) / f["T"]
    return float(np.clip(np.median(rates), -0.5, 0.5))


def surface_from_trades(options: pd.DataFrame, futures: pd.DataFrame,
                        t: pd.Timestamp, iv_source: str = "mark") -> Surface | None:
    """Fit a Surface as of time t from option and futures trades before t."""
    if options.empty or options["iv"].isna().all():
        return None
    rb = basis_rate(futures, t)
    o = options.dropna(subset=["iv", "index_price"]).copy()
    o["T"] = bs.year_frac(t, o["expiry"])
    o = o[o["T"] > 1 / (365 * 24)]
    # Forward at the time of each trade, from that trade's own index price.
    o["F"] = o["index_price"] * np.exp(rb * o["T"])
    o["k"] = np.log(o["strike"] / o["F"])
    o = o[np.where(o["is_call"], o["k"] >= 0, o["k"] < 0)]  # out of the money only
    if iv_source == "mark" and "mark_price" in o:
        o["iv_dec"] = bs.implied_vols(o["mark_price"] * o["F"], o["F"], o["strike"], o["T"], o["is_call"])
    else:
        o["iv_dec"] = o["iv"] / 100
    o = o.dropna(subset=["iv_dec"])

    spot = float(options.sort_values("time")["index_price"].iloc[-1])
    slices = []
    for expiry, g in o.groupby("expiry"):
        if len(g) < MIN_TRADES_PER_EXPIRY:
            continue
        agg = g.groupby("strike").agg(k=("k", "mean"), iv=("iv_dec", "median"),
                                      n=("iv_dec", "size")).reset_index()
        agg = agg[(agg["iv"] > 0.05) & (agg["iv"] < 5)]
        if len(agg) < MIN_POINTS:
            continue
        T = float(bs.year_frac(t, expiry))
        fit = fit_svi(agg["k"].to_numpy(), agg["iv"].to_numpy(), T,
                      weights=np.sqrt(agg["n"].to_numpy()))
        slices.append(Slice(expiry=expiry, T=T, F=spot * np.exp(rb * T), fit=fit,
                            iv_source=f"trades_{iv_source}", quotes=agg))
    if not slices:
        return None
    try:
        return Surface(slices, as_of=t, spot=spot)
    except ValueError:
        return None
