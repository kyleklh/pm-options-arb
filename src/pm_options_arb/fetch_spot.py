"""Spot BTC prices from several public sources, to measure settlement basis.

Why this exists
---------------
The three venues settle on different "BTC prices":
- Deribit: its own BTC/USD index (several exchanges, USD)
- Kalshi: CF Benchmarks BRTI (several exchanges, USD)
- Polymarket: the Binance BTC/USDT price, which is in USDT, not USD

USDT usually trades slightly below $1 (0.999 on Nov 28, 2026), so BTC in
USDT is slightly above BTC in USD: about $60 at BTC = $60,000. For a market an
hour from resolution, $60 can move the probability by 10 cents or more. So
before comparing, a Polymarket strike K (in USDT) must be converted to USD:
K_usd = K * (USDT/USD).

Each snapshot records every source below. One failing source does not fail
the feed; the row is simply missing.

Endpoints (all public, no key):
- Deribit public/get_index_price: btc_usd and usdt_usd indexes
- Binance market data mirror (data-api.binance.vision): BTCUSDT best bid/ask.
  We use the mirror because api.binance.com refuses requests from US IP
  addresses, which includes GitHub's servers.
- Coinbase Exchange: BTC-USD ticker (one of the main BRTI constituents)
- Kraken: XBTUSD ticker (another BRTI constituent)
"""

from __future__ import annotations

import logging

import pandas as pd

from .http import FetchError, get_json

log = logging.getLogger(__name__)


def _deribit(index_name: str) -> dict:
    r = get_json("https://www.deribit.com/api/v2/public/get_index_price",
                 {"index_name": index_name}, retries=2)["result"]
    return {"price": float(r["index_price"])}


def _binance() -> dict:
    r = get_json("https://data-api.binance.vision/api/v3/ticker/bookTicker",
                 {"symbol": "BTCUSDT"}, retries=2)
    bid, ask = float(r["bidPrice"]), float(r["askPrice"])
    return {"price": (bid + ask) / 2, "bid": bid, "ask": ask}


def _coinbase() -> dict:
    r = get_json("https://api.exchange.coinbase.com/products/BTC-USD/ticker", retries=2)
    return {"price": float(r["price"]), "bid": float(r["bid"]), "ask": float(r["ask"])}


def _kraken() -> dict:
    r = get_json("https://api.kraken.com/0/public/Ticker", {"pair": "XBTUSD"}, retries=2)
    t = next(iter(r["result"].values()))
    bid, ask = float(t["b"][0]), float(t["a"][0])
    return {"price": (bid + ask) / 2, "bid": bid, "ask": ask}


SOURCES = {
    # name: (fetch function, quote currency, what it is)
    "deribit_btc_usd": (lambda: _deribit("btc_usd"), "USD", "Deribit BTC index"),
    "deribit_usdt_usd": (lambda: _deribit("usdt_usd"), "USD", "Deribit USDT index (price of 1 USDT)"),
    "binance_btc_usdt": (_binance, "USDT", "Binance BTC/USDT (Polymarket source)"),
    "coinbase_btc_usd": (_coinbase, "USD", "Coinbase BTC-USD (BRTI constituent)"),
    "kraken_btc_usd": (_kraken, "USD", "Kraken XBT/USD (BRTI constituent)"),
}


def fetch_spot() -> pd.DataFrame:
    rows = []
    for name, (fn, ccy, desc) in SOURCES.items():
        try:
            rows.append({"source": name, "quote_ccy": ccy, "description": desc,
                         "fetched_at": pd.Timestamp.now(tz="UTC"), **fn()})
        except (FetchError, KeyError, ValueError, TypeError, StopIteration) as e:
            log.warning("spot source %s failed: %s", name, e)
    if not rows:
        raise FetchError("every spot source failed")
    return pd.DataFrame(rows)


def usdt_usd(spot: pd.DataFrame) -> float | None:
    """Price of 1 USDT in USD from a spot snapshot, if present. Note Deribit
    rounds this index to 3 decimals (0.999), worth about $6 per 0.0001 at
    BTC = $60,000, so basis_ratios() below is the more precise conversion."""
    r = spot.loc[spot["source"] == "deribit_usdt_usd", "price"]
    return float(r.iloc[0]) if len(r) else None


# Used when a snapshot has no spot data (snapshots taken before the spot feed
# existed). 0.999 is Deribit's USDT/USD index on 2026-11-28.
FALLBACK_RATIO = {"polymarket": 0.999, "kalshi": 1.0}


def basis_ratios(spot: pd.DataFrame | None) -> dict[str, tuple[float, str]]:
    """Factor that converts each venue's settlement price into Deribit-index
    USD, measured at the snapshot: K_deribit = K_venue * ratio.

    - Polymarket: Deribit BTC index / Binance BTC/USDT. This folds in both
      the USDT discount and any Binance-specific premium.
    - Kalshi: Deribit BTC index / average of Coinbase and Kraken BTC-USD, our
      stand-in for CF Benchmarks' BRTI (the real BRTI is not free to query).

    Returns {venue: (ratio, "measured" or "assumed")}. This assumes the basis
    at resolution equals the basis now, which is a limitation.
    """
    out = {v: (r, "assumed") for v, r in FALLBACK_RATIO.items()}
    if spot is None or spot.empty:
        return out
    px = spot.groupby("source")["price"].first()
    idx = px.get("deribit_btc_usd")
    if idx is None or not idx > 0:
        return out
    if px.get("binance_btc_usdt", 0) > 0:
        out["polymarket"] = (float(idx / px["binance_btc_usdt"]), "measured")
    brti = [px[s] for s in ("coinbase_btc_usd", "kraken_btc_usd") if px.get(s, 0) > 0]
    if brti:
        out["kalshi"] = (float(idx / (sum(brti) / len(brti))), "measured")
    return out
