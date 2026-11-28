"""Fetch Polymarket "Bitcoin above $K on date T" markets (no key needed).

How these markets work
----------------------
Polymarket groups related yes/no markets into an "event". The event
"Bitcoin above ___ on November 28?" holds one market per strike, for example
"Will the price of Bitcoin be above $60,000 on November 28?". A YES share pays
$1 if true and $0 if not, so a YES price of 0.62 is the crowd's rough 62%
probability.

Resolution rules (read from the event descriptions, November 2026):
- Daily series ("btc-multi-strikes-weekly", one event per day): resolves on
  the Binance BTC/USDT 1-minute candle closing at 12:00 noon ET. Note this is
  BTC priced in USDT on one exchange, not a BTC/USD index.
- Hourly series ("bitcoin-multi-strikes-hourly"): resolves on the close of the
  Binance BTC/USDT 1-hour candle ending at the hour in the title.
The market's `endDate` is the resolution moment in UTC.

APIs (https://docs.polymarket.com/):
- Gamma API (gamma-api.polymarket.com) for discovery: series, events, markets,
  plus a cached best bid / best ask.
- CLOB API (clob.polymarket.com) for the live order book. We prefer its top of
  book (and the size available there) over Gamma's cached numbers.

Fees: each market carries a `feeSchedule`. Docs give the taker fee as
C * rate * p * (1 - p) in USDC for C shares at price p; makers pay nothing.
We store the schedule so the comparison step can apply it.
"""

from __future__ import annotations

import json
import logging
import re

import pandas as pd

from .http import FetchError, get_json, post_json

log = logging.getLogger(__name__)

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

SERIES_SLUGS = ("btc-multi-strikes-weekly", "bitcoin-multi-strikes-hourly")
TITLE_RE = re.compile(r"^bitcoin above .* on ", re.IGNORECASE)
STRIKE_RE = re.compile(r"\$?([\d,]+(?:\.\d+)?)\s*([kK])?")


def _maybe_json(x):
    """Gamma returns some list fields as JSON-encoded strings."""
    if isinstance(x, str) and x.startswith("["):
        return json.loads(x)
    return x


def parse_strike(market: dict) -> float | None:
    """Strike from groupItemTitle ("60,000") or, failing that, the question."""
    for text in (market.get("groupItemTitle"), market.get("question")):
        if not text:
            continue
        m = STRIKE_RE.search(text.replace("$", " $"))
        if m and m.group(1).replace(",", "").replace(".", "").isdigit():
            val = float(m.group(1).replace(",", ""))
            if m.group(2):
                val *= 1000
            if val > 100:  # guard against matching a day number like "28"
                return val
    return None


def settlement_label(description: str) -> str:
    d = (description or "").lower()
    if "1 hour candle" in d or '"1h"' in d:
        return "binance_btcusdt_1h_close"
    if "1 minute candle" in d or '"1m"' in d:
        return "binance_btcusdt_1m_close"
    return "unknown"


def parse_events(events: list[dict]) -> pd.DataFrame:
    """Flatten events into one row per (strike) market."""
    rows = []
    for ev in events:
        if not TITLE_RE.match(ev.get("title", "")):
            continue
        desc = ev.get("description", "")
        for m in ev.get("markets", []) or []:
            if m.get("closed") or not m.get("active", True):
                continue
            tokens = _maybe_json(m.get("clobTokenIds")) or [None, None]
            outcomes = _maybe_json(m.get("outcomes")) or ["Yes", "No"]
            lowered = [str(o).lower() for o in outcomes]
            yes_idx = lowered.index("yes") if "yes" in lowered else 0
            fee = m.get("feeSchedule") or {}
            rows.append({
                "venue": "polymarket",
                "event_id": ev.get("id"),
                "event_slug": ev.get("slug"),
                "series_slug": ev.get("seriesSlug"),
                "market_id": m.get("id"),
                "question": m.get("question"),
                "strike": parse_strike(m),
                "direction": "above",  # YES pays if price is strictly higher
                "resolution_time": m.get("endDate"),
                "settlement_source": settlement_label(desc),
                "rules_text": desc,
                "yes_token_id": tokens[yes_idx],
                "gamma_best_bid": m.get("bestBid"),
                "gamma_best_ask": m.get("bestAsk"),
                "last_price": m.get("lastTradePrice"),
                "volume": m.get("volumeNum"),
                "liquidity": m.get("liquidityNum"),
                "fees_enabled": m.get("feesEnabled"),
                "fee_rate": fee.get("rate"),
                "fee_exponent": fee.get("exponent"),
                "fee_taker_only": fee.get("takerOnly"),
                "tick_size": m.get("orderPriceMinTickSize"),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["resolution_time"] = pd.to_datetime(df["resolution_time"], utc=True)
    return df


def top_of_book(book: dict) -> dict:
    """Best bid/ask and their sizes from one CLOB book.

    The CLOB lists bids from worst to best and asks from worst to best, but we
    take max/min explicitly instead of trusting the order.
    """
    bids = [(float(b["price"]), float(b["size"])) for b in book.get("bids", [])]
    asks = [(float(a["price"]), float(a["size"])) for a in book.get("asks", [])]
    bb = max(bids, default=(None, None))
    ba = min(asks, default=(None, None))
    return {"yes_bid": bb[0], "yes_bid_size": bb[1],
            "yes_ask": ba[0], "yes_ask_size": ba[1]}


def fetch_books(token_ids: list[str], chunk: int = 100) -> pd.DataFrame:
    rows = []
    for i in range(0, len(token_ids), chunk):
        part = token_ids[i:i + chunk]
        books = post_json(f"{CLOB}/books", [{"token_id": t} for t in part])
        for b in books:
            rows.append({"yes_token_id": b.get("asset_id"), **top_of_book(b)})
    return pd.DataFrame(rows)


def fetch_events() -> list[dict]:
    """Open events from the known BTC threshold series, plus a text search
    as a safety net in case Polymarket starts a new series."""
    events: dict[str, dict] = {}
    for slug in SERIES_SLUGS:
        series = get_json(f"{GAMMA}/series", {"slug": slug})
        for s in series or []:
            for ev in get_json(f"{GAMMA}/events",
                               {"series_id": s["id"], "closed": "false", "limit": 200}):
                events[ev["id"]] = ev
    try:
        found = get_json(f"{GAMMA}/public-search",
                         {"q": "bitcoin above", "events_status": "active",
                          "limit_per_type": 50})
        for ev in found.get("events", []) or []:
            events.setdefault(ev["id"], ev)
    except FetchError as e:
        log.warning("Polymarket search failed (series results still used): %s", e)
    return list(events.values())


def fetch_markets() -> pd.DataFrame:
    """One row per open "BTC above K at time T" market with live bid/ask.

    `yes_bid` / `yes_ask` come from the CLOB order book; if that call fails we
    fall back to Gamma's cached best bid / ask and flag it in `book_source`.
    """
    df = parse_events(fetch_events())
    if df.empty:
        return df
    try:
        books = fetch_books(df["yes_token_id"].dropna().tolist())
        df = df.merge(books, on="yes_token_id", how="left")
        df["book_source"] = "clob"
    except FetchError as e:
        log.warning("Polymarket CLOB books failed, using Gamma quotes: %s", e)
        df["yes_bid"], df["yes_ask"] = df["gamma_best_bid"], df["gamma_best_ask"]
        df["yes_bid_size"] = df["yes_ask_size"] = None
        df["book_source"] = "gamma"
    return df.sort_values(["resolution_time", "strike"]).reset_index(drop=True)
