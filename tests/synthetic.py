"""Synthetic Deribit snapshots generated from known smiles, shared by tests."""

import numpy as np
import pandas as pd

from pm_options_arb import bs
from pm_options_arb.svi import SVI

AS_OF = pd.Timestamp("2026-11-28 08:00", tz="UTC")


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
