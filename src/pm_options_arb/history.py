"""Historical data for the backtest, from free public APIs, cached on disk.

What we pull and why
--------------------
- Polymarket daily "Bitcoin above ___ on DATE?" events (closed), with each
  market's outcome and hourly price history (Gamma API + CLOB
  /prices-history). Available from August 2025. Price history is a single
  price per point, not a bid and ask, so the backtest assumes a spread.
- Kalshi KXBTCD 5 PM ET events (settled), with each market's result, its
  official settlement value, and hourly candles of the YES bid and ask.
  Available from February 2026. Kalshi moves markets settled before a cutoff
  date (2026-09-28 when checked) to separate /historical/ endpoints, with
  slightly different field names; both are handled here.
- Deribit option trades (history.deribit.com), each carrying the implied vol
  of the trade and the BTC index at that moment. There is no free history of
  Deribit quotes, so we rebuild each past smile from trades (hist_surface.py).
  Also Deribit futures trades, to estimate the forward curve.
- Binance BTC/USDT 1 minute candles (Polymarket's actual settlement source),
  to convert Polymarket strikes from USDT to USD at entry time.

Caching
-------
Settled markets never change, so every response is saved under
data/history/ and reused. The first full run takes a while (thousands of
requests, spaced out politely); later runs read from disk in seconds.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import storage
from .fetch_polymarket import parse_strike
from .http import FetchError, get_json

log = logging.getLogger(__name__)

CACHE = storage.ROOT / "data" / "history"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
DERIBIT_HIST = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
BINANCE = "https://data-api.binance.vision/api/v3/klines"
POLY_DAILY_SERIES = 45      # "BTC Multi Strikes Weekly": one event per day, noon ET
PAUSE = 0.08                # seconds between uncached requests, to be polite


# ---------------------------------------------------------------- cache

def _key(url: str, params: dict | None) -> str:
    raw = url + "?" + json.dumps(params or {}, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()


def cached_json(url: str, params: dict | None = None, folder: str = "json") -> object:
    """GET a URL once and keep the JSON on disk forever after."""
    path = CACHE / folder / f"{_key(url, params)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    data = get_json(url, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(PAUSE)
    return data


def cached_frame(name: str, folder: str, build) -> pd.DataFrame:
    """Cache a DataFrame as parquet (used for bulky Deribit trades)."""
    path = CACHE / folder / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


# ---------------------------------------------------------------- Polymarket

def polymarket_daily_markets() -> pd.DataFrame:
    """Every resolved market in the daily 'Bitcoin above ___' series, one row
    per strike, with the outcome (1 if BTC finished above, else 0)."""
    events, offset = [], 0
    while True:  # the event list grows daily, so it is fetched fresh, not cached
        page = get_json(f"{GAMMA}/events", {"series_id": POLY_DAILY_SERIES, "closed": "true",
                                            "limit": 100, "offset": offset})
        if not page:
            break
        events += page
        offset += 100
    rows = []
    for ev in events:
        desc = ev.get("description", "")
        if not ev.get("title", "").startswith("Bitcoin above ___") or "1 minute candle" not in desc:
            continue  # other formats in the series (one-off strikes, older rules)
        for m in ev.get("markets") or []:
            try:
                outcomes = json.loads(m.get("outcomes") or "[]")
                prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                tokens = json.loads(m.get("clobTokenIds") or "[]")
            except (ValueError, TypeError):
                continue
            if len(prices) != 2 or sorted(prices) != [0.0, 1.0] or not tokens:
                continue  # unresolved, or split 50/50 by a fallback rule
            yes = [o.lower() for o in outcomes].index("yes") if "Yes" in outcomes else 0
            fee = m.get("feeSchedule") or {}
            rows.append({
                "venue": "polymarket", "event_id": ev["id"], "market_id": m["id"],
                "question": m.get("question"), "strike": parse_strike(m),
                "resolution_time": pd.Timestamp(m.get("endDate") or ev["endDate"]),
                "outcome": int(prices[yes] == 1.0), "yes_token_id": tokens[yes],
                # Older markets may predate the fee fields; assume the current
                # 0.01 taker rate then, which is the conservative choice.
                "fee_rate": fee.get("rate", 0.01),
                "fees_enabled": m.get("feesEnabled", True),
            })
    df = pd.DataFrame(rows).dropna(subset=["strike"])
    df["resolution_time"] = pd.to_datetime(df["resolution_time"], utc=True)
    return df.sort_values(["resolution_time", "strike"]).reset_index(drop=True)


def polymarket_history(token_id: str, resolution_time: pd.Timestamp,
                       lookback_h: float = 50) -> pd.DataFrame:
    """Price history (10 minute points) for one YES token before resolution."""
    end = int(resolution_time.timestamp())
    data = cached_json(f"{CLOB}/prices-history",
                       {"market": token_id, "startTs": end - int(lookback_h * 3600),
                        "endTs": end, "fidelity": 10}, folder="polymarket")
    h = pd.DataFrame(data.get("history", []))
    if h.empty:
        return pd.DataFrame(columns=["time", "price"])
    return pd.DataFrame({"time": pd.to_datetime(h["t"], unit="s", utc=True),
                         "price": h["p"].astype(float)})


# ---------------------------------------------------------------- Kalshi

def kalshi_daily_events(series: str = "KXBTCD", hour_suffix: str = "17") -> pd.DataFrame:
    """Settled KXBTCD events at 5 PM ET (event tickers end in '17')."""
    rows, cursor = [], None
    while True:
        params = {"series_ticker": series, "status": "settled", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        page = get_json(f"{KALSHI}/events", params)
        rows += page.get("events", [])
        cursor = page.get("cursor")
        if not cursor:
            break
    ev = pd.DataFrame(rows).drop_duplicates("event_ticker")
    ev = ev[ev["event_ticker"].str.endswith(hour_suffix)].copy()
    ev["resolution_time"] = ev["event_ticker"].map(ticker_time)
    return ev.dropna(subset=["resolution_time"]).sort_values("resolution_time").reset_index(drop=True)


def ticker_time(event_ticker: str) -> pd.Timestamp | None:
    """Resolution time from a Kalshi BTC event ticker such as KXBTCD-26NOV2817
    (2026-11-28 at 17:00 New York time) or the older BTCD-24JUN1017. Times in
    tickers are Eastern, so this handles the daylight saving shift: 5 PM ET is
    21:00 UTC in summer and 22:00 UTC in winter. Some old events have no
    strike_date field, which is why we parse the ticker instead."""
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})(\d{2})$", event_ticker)
    if not m:
        return None
    yy, mon, dd, hh = m.groups()
    local = pd.Timestamp(f"20{yy}-{mon}-{dd} {hh}:00").tz_localize("America/New_York")
    return local.tz_convert("UTC")


def kalshi_event_markets(event_ticker: str) -> pd.DataFrame:
    """All strikes of one settled event, from the live or the historical API."""
    out = []
    for base, folder in ((f"{KALSHI}/markets", "kalshi"), (f"{KALSHI}/historical/markets", "kalshi_hist")):
        cursor = None
        while True:
            params = {"event_ticker": event_ticker, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            page = cached_json(base, params, folder=folder)
            out += page.get("markets", [])
            cursor = page.get("cursor")
            if not cursor or not page.get("markets"):
                break
        if out:
            source = "historical" if "historical" in base else "live"
            break
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out)
    df = df[df["strike_type"].eq("greater") & df["result"].isin(["yes", "no"])]
    return pd.DataFrame({
        "venue": "kalshi", "event_id": df["event_ticker"], "market_id": df["ticker"],
        "strike": df["floor_strike"].astype(float),
        "resolution_time": pd.to_datetime(df["close_time"], utc=True),
        "outcome": (df["result"] == "yes").astype(int),
        "settlement_value": pd.to_numeric(df["expiration_value"], errors="coerce"),
        "api": source, "fee_multiplier": 1.0,
    })


def _candle_value(c: dict, side: str, field: str = "close") -> float | None:
    """One field (close, high, low) of a candle's YES bid, YES ask or trade
    price, in either API format (live: "close_dollars", historical: "close")."""
    d = c.get(side) or {}
    v = d.get(f"{field}_dollars", d.get(field))
    return None if v in (None, "") else float(v)


def kalshi_candles(ticker: str, api: str, resolution_time: pd.Timestamp,
                   lookback_h: float = 50) -> pd.DataFrame:
    """Hourly candles for one market. Each row's `time` is the end of the
    hour; yes_bid / yes_ask are the last quotes in that hour, trade_high /
    trade_low the highest and lowest trade prices in it (empty if no trade)."""
    end = int(resolution_time.timestamp())
    params = {"start_ts": end - int(lookback_h * 3600), "end_ts": end, "period_interval": 60}
    if api == "historical":
        url, folder = f"{KALSHI}/historical/markets/{ticker}/candlesticks", "kalshi_hist"
    else:
        url, folder = f"{KALSHI}/series/{ticker.split('-')[0]}/markets/{ticker}/candlesticks", "kalshi"
    data = cached_json(url, params, folder=folder)
    rows = [{"time": pd.Timestamp(c["end_period_ts"], unit="s", tz="UTC"),
             "yes_bid": _candle_value(c, "yes_bid"), "yes_ask": _candle_value(c, "yes_ask"),
             "trade_high": _candle_value(c, "price", "high"), "trade_low": _candle_value(c, "price", "low")}
            for c in data.get("candlesticks", [])]
    return pd.DataFrame(rows, columns=["time", "yes_bid", "yes_ask", "trade_high", "trade_low"])


# ---------------------------------------------------------------- Deribit

def _trades(kind: str, start_ms: int, end_ms: int) -> list[dict]:
    """All trades of one kind in [start, end], following Deribit's pages."""
    out = []
    while True:
        r = get_json(DERIBIT_HIST, {"currency": "BTC", "kind": kind, "start_timestamp": start_ms,
                                    "end_timestamp": end_ms, "count": 1000, "sorting": "asc"})
        res = r["result"]
        out += res["trades"]
        time.sleep(PAUSE)
        if not res.get("has_more") or not res["trades"]:
            return out
        start_ms = res["trades"][-1]["timestamp"] + 1


def deribit_option_trades(t: pd.Timestamp, window_h: float = 4.0) -> pd.DataFrame:
    """Option trades in the `window_h` hours before t (only fields we use,
    only expiries within 45 days, to keep the cache small)."""
    end = int(t.timestamp() * 1000)

    def build():
        tr = _trades("option", end - int(window_h * 3600e3), end)
        df = pd.DataFrame(tr, columns=["timestamp", "instrument_name", "iv", "index_price",
                                       "price", "mark_price", "amount"])
        return df

    df = cached_frame(f"opt_{t:%Y%m%dT%H%M}_{window_h:g}h", "deribit", build)
    if df.empty:
        return df
    parts = df["instrument_name"].str.split("-", expand=True)
    df = df.assign(expiry=pd.to_datetime(parts[1], format="%d%b%y", utc=True) + pd.Timedelta(hours=8),
                   strike=parts[2].astype(float), is_call=parts[3].eq("C"),
                   time=pd.to_datetime(df["timestamp"], unit="ms", utc=True))
    return df[(df["expiry"] > t) & (df["expiry"] <= t + pd.Timedelta(days=45))]


def deribit_future_trades(t: pd.Timestamp, window_min: float = 15.0) -> pd.DataFrame:
    end = int(t.timestamp() * 1000)

    def build():
        tr = _trades("future", end - int(window_min * 60e3), end)
        return pd.DataFrame(tr, columns=["timestamp", "instrument_name", "index_price", "price", "amount"])

    return cached_frame(f"fut_{t:%Y%m%dT%H%M}_{window_min:g}m", "deribit", build)


# ---------------------------------------------------------------- Binance

def binance_close(t: pd.Timestamp) -> float | None:
    """Close of the Binance BTC/USDT 1 minute candle that ends at t."""
    start = int((t - pd.Timedelta(minutes=1)).timestamp() * 1000)
    try:
        k = cached_json(BINANCE, {"symbol": "BTCUSDT", "interval": "1m", "startTime": start, "limit": 1},
                        folder="binance")
    except FetchError as e:
        log.warning("Binance kline failed at %s: %s", t, e)
        return None
    return float(k[0][4]) if k else None


def value_at(series: pd.DataFrame, t: pd.Timestamp, col: str, max_age_h: float = 3.0):
    """Last value of `col` at or before t, if it is not older than max_age_h."""
    s = series[(series["time"] <= t) & series[col].notna()]
    if s.empty or (t - s["time"].iloc[-1]) > pd.Timedelta(hours=max_age_h):
        return np.nan
    return float(s[col].iloc[-1])
