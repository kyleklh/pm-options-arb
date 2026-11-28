"""Offline tests for the fetchers' parsing logic.

These use small hand-written payloads shaped like the real API responses
(captured November 2026), so they run without network access.
"""

import pandas as pd
import pytest

from pm_options_arb import fetch_deribit, fetch_kalshi, fetch_polymarket
from pm_options_arb.http import FetchError


# ---------- Deribit ----------

def test_deribit_parse_and_merge(monkeypatch):
    instruments = {"result": [{
        "instrument_name": "BTC-28NOV26-60000-C", "strike": 60000.0,
        "option_type": "call", "expiration_timestamp": 1795852800000,
        "settlement_period": "day", "tick_size": 0.0001,
        "taker_commission": 0.0003, "maker_commission": 0.0003,
    }]}
    book = {"result": [{
        "instrument_name": "BTC-28NOV26-60000-C", "bid_price": 0.01, "ask_price": 0.011,
        "mid_price": 0.0105, "mark_price": 0.0104, "last": 0.0102, "mark_iv": 55.0,
        "underlying_price": 60010.0, "underlying_index": "SYN.BTC-28NOV26",
        "estimated_delivery_price": 60000.0, "interest_rate": 0.0,
        "open_interest": 10.0, "volume": 1.0, "creation_timestamp": 1795838456592,
    }]}

    def fake_get(url, params=None, **kw):
        return instruments if "get_instruments" in url else book

    monkeypatch.setattr(fetch_deribit, "get_json", fake_get)
    df = fetch_deribit.fetch_options()
    row = df.iloc[0]
    assert row.strike == 60000 and row.option_type == "call"
    assert row.bid_btc == 0.01 and row.mark_iv_pct == 55.0
    # Deribit expiries are 08:00 UTC.
    assert row.expiry == pd.Timestamp("2026-11-28 08:00", tz="UTC")


def test_deribit_bad_payload():
    with pytest.raises(ValueError):
        fetch_deribit._result({"error": {"code": 10028}})


# ---------- Polymarket ----------

POLY_EVENT = {
    "id": "1", "slug": "bitcoin-above-on-november-28-2026",
    "title": "Bitcoin above ___ on November 28?", "seriesSlug": "btc-multi-strikes-weekly",
    "description": 'Resolves on the Binance 1 minute candle for BTC/USDT closing at 12:00 ET.',
    "markets": [
        {"id": "m1", "question": "Will the price of Bitcoin be above $60,000 on November 28?",
         "groupItemTitle": "60,000", "endDate": "2026-11-28T17:00:00Z", "active": True,
         "closed": False, "outcomes": '["Yes", "No"]', "clobTokenIds": '["tokYES", "tokNO"]',
         "bestBid": 0.54, "bestAsk": 0.55, "lastTradePrice": 0.55,
         "feeSchedule": {"rate": 0.01, "exponent": 1, "takerOnly": True}},
        {"id": "m2", "question": "closed one", "groupItemTitle": "58,000",
         "endDate": "2026-11-28T17:00:00Z", "closed": True},
    ],
}


@pytest.mark.parametrize("market,expected", [
    ({"groupItemTitle": "60,000"}, 60000.0),
    ({"groupItemTitle": None, "question": "Will Bitcoin be above $72.5k on Dec 3?"}, 72500.0),
    ({"question": "Bitcoin above 61,200 on November 27, 11PM ET?"}, 61200.0),
])
def test_polymarket_parse_strike(market, expected):
    assert fetch_polymarket.parse_strike(market) == expected


def test_polymarket_parse_events_skips_closed_and_other_titles():
    other = {"id": "2", "title": "What price will Bitcoin hit in November?", "markets": []}
    df = fetch_polymarket.parse_events([POLY_EVENT, other])
    assert len(df) == 1
    row = df.iloc[0]
    assert row.strike == 60000 and row.yes_token_id == "tokYES"
    assert row.settlement_source == "binance_btcusdt_1m_close"
    assert row.fee_rate == 0.01


def test_polymarket_top_of_book_ignores_order():
    book = {"bids": [{"price": "0.52", "size": "10"}, {"price": "0.54", "size": "7"}],
            "asks": [{"price": "0.57", "size": "3"}, {"price": "0.55", "size": "5"}]}
    tob = fetch_polymarket.top_of_book(book)
    assert tob == {"yes_bid": 0.54, "yes_bid_size": 7.0, "yes_ask": 0.55, "yes_ask_size": 5.0}


def test_polymarket_falls_back_to_gamma_when_clob_fails(monkeypatch):
    monkeypatch.setattr(fetch_polymarket, "fetch_events", lambda: [POLY_EVENT])

    def boom(*a, **k):
        raise FetchError("down")

    monkeypatch.setattr(fetch_polymarket, "fetch_books", boom)
    df = fetch_polymarket.fetch_markets()
    assert df.iloc[0].yes_bid == 0.54 and df.iloc[0].book_source == "gamma"


# ---------- Kalshi ----------

def test_kalshi_parse_markets():
    markets = [
        {"ticker": "KXBTCD-26NOV2817-T59999.99", "event_ticker": "KXBTCD-26NOV2817",
         "strike_type": "greater", "floor_strike": 59999.99, "close_time": "2026-11-28T22:00:00Z",
         "expected_expiration_time": "2026-11-28T22:05:00Z", "yes_bid_dollars": "0.4900",
         "yes_ask_dollars": "0.5000", "last_price_dollars": "0.5000",
         "yes_bid_size_fp": "100.00", "yes_ask_size_fp": "50.00", "volume_fp": "0", "status": "active"},
        # Empty book: bid 0 and ask 1 mean nobody is quoting.
        {"ticker": "KXBTCD-26NOV2817-T80000", "event_ticker": "KXBTCD-26NOV2817",
         "strike_type": "greater", "floor_strike": 80000, "close_time": "2026-11-28T22:00:00Z",
         "yes_bid_dollars": "0.0000", "yes_ask_dollars": "1.0000"},
        {"ticker": "range", "strike_type": "between"},
    ]
    df = fetch_kalshi.parse_markets(markets, {"fee_type": "quadratic", "fee_multiplier": 1})
    assert len(df) == 2
    a, b = df.iloc[0], df.iloc[1]
    assert a.yes_bid == 0.49 and a.yes_ask == 0.50 and a.strike == 59999.99
    assert a.resolution_time == pd.Timestamp("2026-11-28 22:00", tz="UTC")
    assert pd.isna(b.yes_bid) and pd.isna(b.yes_ask)


def test_kalshi_pagination(monkeypatch):
    pages = iter([{"markets": [{"a": 1}], "cursor": "next"}, {"markets": [{"a": 2}], "cursor": ""}])
    monkeypatch.setattr(fetch_kalshi, "get_json", lambda url, params=None, **kw: next(pages))
    assert len(fetch_kalshi.fetch_series_markets("KXBTCD")) == 2


# ---------- Spot ----------

def test_spot_one_source_failing_does_not_fail_feed(monkeypatch):
    from pm_options_arb import fetch_spot

    def broken():
        raise FetchError("451 from this region")

    monkeypatch.setattr(fetch_spot, "SOURCES", {
        "ok": (lambda: {"price": 1.0}, "USD", "fine"),
        "bad": (broken, "USD", "blocked"),
    })
    df = fetch_spot.fetch_spot()
    assert list(df.source) == ["ok"]


def test_spot_all_failing_raises(monkeypatch):
    from pm_options_arb import fetch_spot

    def broken():
        raise FetchError("down")

    monkeypatch.setattr(fetch_spot, "SOURCES", {"bad": (broken, "USD", "x")})
    with pytest.raises(FetchError):
        fetch_spot.fetch_spot()
