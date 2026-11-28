"""Fetch Kalshi "Bitcoin price above $K" markets (public, no key needed).

How these markets work
----------------------
Kalshi's KXBTCD series ("Bitcoin price Above/below") lists events at fixed
times, for example 5 PM EST on a given day, or hourly. Each event has many
markets, one per strike: "BTC above 59,999.99 at 5 PM EST?". YES pays $1.

Resolution rule (from each market's `rules_primary`, November 2026): the
simple average of the 60 seconds of CF Benchmarks' Bitcoin Real-Time Index
(BRTI) before the event time must be above the strike. BRTI is a BTC/USD index
built from several exchanges, which is different from both Deribit's index and
Polymarket's Binance BTC/USDT candle.

`close_time` is the measurement moment (the end of that 60 second window), so
we use it as the resolution time. `expected_expiration_time` is a few minutes
later, when Kalshi actually settles.

API: https://api.elections.kalshi.com/trade-api/v2 (docs.kalshi.com). Prices
are dollar strings like "0.4900" in fields ending `_dollars`, and sizes are
strings ending `_fp`. Older integer-cent fields (yes_bid, yes_ask) are gone.

Fees: the series reports `fee_type` and `fee_multiplier`; we store both. The
exact formula is applied in the comparison step.
"""

from __future__ import annotations

import pandas as pd

from .http import get_json

BASE = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = ("KXBTCD",)


def _f(x):
    """Kalshi sends numbers as strings; empty string means no value."""
    if x is None or x == "":
        return None
    return float(x)


def parse_markets(markets: list[dict], series_info: dict | None = None) -> pd.DataFrame:
    series_info = series_info or {}
    rows = []
    for m in markets:
        # "greater" means YES if the value is above floor_strike. Other types
        # ("less", "between") are not threshold-above markets, so we skip them.
        if m.get("strike_type") != "greater":
            continue
        yes_bid = _f(m.get("yes_bid_dollars"))
        yes_ask = _f(m.get("yes_ask_dollars"))
        rows.append({
            "venue": "kalshi",
            "series": m.get("event_ticker", "").split("-")[0],
            "event_id": m.get("event_ticker"),
            "market_id": m.get("ticker"),
            "question": f'{m.get("title", "")} {m.get("yes_sub_title", "")}'.strip(),
            "strike": _f(m.get("floor_strike")),
            "direction": "above",
            "resolution_time": m.get("close_time"),
            "settle_time": m.get("expected_expiration_time"),
            "settlement_source": "cf_brti_60s_avg",
            "rules_text": m.get("rules_primary"),
            # A yes bid of 0 means no one is bidding; treat as missing.
            "yes_bid": yes_bid if yes_bid else None,
            "yes_ask": yes_ask if yes_ask is not None and yes_ask < 1 else None,
            "yes_bid_size": _f(m.get("yes_bid_size_fp")),
            "yes_ask_size": _f(m.get("yes_ask_size_fp")),
            "last_price": _f(m.get("last_price_dollars")),
            "volume": _f(m.get("volume_fp")),
            "open_interest": _f(m.get("open_interest_fp")),
            "fee_type": series_info.get("fee_type"),
            "fee_multiplier": series_info.get("fee_multiplier"),
            "status": m.get("status"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        for c in ("resolution_time", "settle_time"):
            df[c] = pd.to_datetime(df[c], utc=True)
    return df


def fetch_series_markets(series_ticker: str) -> list[dict]:
    """All open markets in a series, following Kalshi's cursor pagination."""
    out, cursor = [], None
    while True:
        params = {"series_ticker": series_ticker, "status": "open", "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        page = get_json(f"{BASE}/markets", params)
        out.extend(page.get("markets", []))
        cursor = page.get("cursor")
        if not cursor:
            return out


def fetch_markets(series: tuple[str, ...] = SERIES) -> pd.DataFrame:
    frames = []
    for s in series:
        info = get_json(f"{BASE}/series/{s}").get("series", {})
        frames.append(parse_markets(fetch_series_markets(s), info))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        return df
    return df.sort_values(["resolution_time", "strike"]).reset_index(drop=True)
