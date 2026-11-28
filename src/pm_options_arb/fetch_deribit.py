"""Fetch BTC option quotes from Deribit's public API (no key needed).

Background for the self-taught reader
-------------------------------------
A European call option with strike K and expiry T pays max(S_T - K, 0) at T,
where S_T is the BTC price at expiry. A put pays max(K - S_T, 0). Option
prices across many strikes encode the market's view of where S_T will land.
Later (pricing step) we turn that into P(S_T > K).

Deribit specifics that matter:
- Instrument names look like "BTC-28NOV26-60000-C": underlying, expiry date,
  strike in USD, and C (call) or P (put).
- Deribit options are "inverse": prices are quoted in BTC, not USD. A call
  quoted at 0.0100 with BTC at $60,000 costs about $600. We keep the raw BTC
  quotes and the underlying price so the pricing step can convert.
- `underlying_price` is the forward price for that expiry (Deribit uses the
  matching future, or a synthetic one). This is the "F" in Black's formula.
- `mark_iv` is Deribit's own fair implied volatility, in percent (56.4 means
  56.4% per year). Bid and ask come as prices; the summary endpoint does not
  give bid/ask IVs, so we will back those out ourselves later.
- All options expire and settle at 08:00 UTC on the expiry date, against the
  Deribit BTC index averaged over the 30 minutes before 08:00.

Endpoints (https://docs.deribit.com/):
- public/get_instruments: static info (strike, expiry timestamp, call/put).
- public/get_book_summary_by_currency: live bid, ask, mark, IV for every option
  in one call.
- public/get_index_price: the BTC/USD spot index.
"""

from __future__ import annotations

import pandas as pd

from .http import get_json

BASE = "https://www.deribit.com/api/v2"


def _result(payload: dict) -> list | dict:
    """Deribit wraps every answer as {"jsonrpc": "2.0", "result": ...}."""
    if "result" not in payload:
        raise ValueError(f"Unexpected Deribit payload: {str(payload)[:200]}")
    return payload["result"]


def parse_instruments(raw: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(raw)
    cols = {
        "instrument_name": "instrument",
        "strike": "strike",
        "option_type": "option_type",  # "call" or "put"
        "expiration_timestamp": "expiry_ms",
        "settlement_period": "settlement_period",  # day / week / month / quarter
        "tick_size": "tick_size",
        "taker_commission": "taker_commission",
        "maker_commission": "maker_commission",
    }
    df = df[[c for c in cols if c in df.columns]].rename(columns=cols)
    df["expiry"] = pd.to_datetime(df.pop("expiry_ms"), unit="ms", utc=True)
    return df


def parse_book_summary(raw: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(raw)
    cols = {
        "instrument_name": "instrument",
        "bid_price": "bid_btc",
        "ask_price": "ask_btc",
        "mid_price": "mid_btc",
        "mark_price": "mark_btc",
        "last": "last_btc",
        "mark_iv": "mark_iv_pct",
        "underlying_price": "underlying_price",
        "underlying_index": "underlying_index",
        "estimated_delivery_price": "index_price",
        "interest_rate": "interest_rate",
        "open_interest": "open_interest",
        "volume": "volume_24h",
        "creation_timestamp": "quote_ms",
    }
    df = df[[c for c in cols if c in df.columns]].rename(columns=cols)
    df["quote_time"] = pd.to_datetime(df.pop("quote_ms"), unit="ms", utc=True)
    return df


def fetch_options(currency: str = "BTC") -> pd.DataFrame:
    """Return one row per live option with strike, expiry, quotes and IV.

    Prices ending in `_btc` are in BTC per contract (1 contract = 1 BTC).
    Missing bid or ask means nobody is quoting that side right now.
    """
    inst = parse_instruments(
        _result(get_json(f"{BASE}/public/get_instruments",
                         {"currency": currency, "kind": "option", "expired": "false"}))
    )
    book = parse_book_summary(
        _result(get_json(f"{BASE}/public/get_book_summary_by_currency",
                         {"currency": currency, "kind": "option"}))
    )
    # Inner join: drop anything listed in one call but not the other (can
    # happen if an option is created or expires between the two requests).
    df = inst.merge(book, on="instrument", how="inner")
    df["currency"] = currency
    df["venue"] = "deribit"
    return df.sort_values(["expiry", "strike", "option_type"]).reset_index(drop=True)


def fetch_index_price(index_name: str = "btc_usd") -> float:
    """BTC/USD spot index that Deribit settles against."""
    return float(_result(get_json(f"{BASE}/public/get_index_price",
                                  {"index_name": index_name}))["index_price"])
