# pm-options-arb

A research project that asks one question: **do prediction markets and the
options market disagree about the odds of BTC finishing above a price, and does
that disagreement survive fees and spreads?**

- Prediction markets (Polymarket, Kalshi) list contracts like "BTC above $K on
  date T". A YES price of $0.62 roughly means the crowd thinks there is a 62%
  chance.
- Deribit lists BTC options. Option prices across strikes contain an implied
  probability for the same event (the "risk-neutral" probability).
- If the two numbers differ by more than the cost of trading, that is a gap
  worth studying.

This project is research only. It uses free, public, no-key APIs and never
places trades.

## Status

- [x] Environment, repo, and project layout
- [x] Fetchers (Deribit, Polymarket, Kalshi)
- [ ] Snapshot logger (cron every 10 minutes)
- [ ] Pricing (SVI smile fit, digital probabilities, expiry interpolation)
- [ ] Comparison (matching, gaps after fees and spread, plots)
- [ ] Validation tests
- [ ] Findings

## Setup

Requires Python 3.11 or newer.

```bash
# Windows (Git Bash or PowerShell)
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e .

# macOS / Linux
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

Run the tests:

```bash
.venv/Scripts/python -m pytest
```

## Layout

```
src/pm_options_arb/   library code (fetchers, pricing, comparison)
data/snapshots/       timestamped parquet snapshots (not committed)
notebooks/            exploration and plots
tests/                unit tests
```

## Data sources

All endpoints are public and need no account or API key. Checked against the
live APIs and docs in November 2026.

| Venue | What we pull | Endpoints | Module |
|---|---|---|---|
| Deribit | Every live BTC option: strike, expiry, bid, ask, mark, mark IV, forward (underlying) price | `public/get_instruments`, `public/get_book_summary_by_currency`, `public/get_index_price` | `fetch_deribit.py` |
| Polymarket | "Bitcoin above ___ on DATE?" events, one market per strike, with live order book top | Gamma `/series`, `/events`, `/public-search`; CLOB `POST /books` | `fetch_polymarket.py` |
| Kalshi | `KXBTCD` "Bitcoin price above $K" markets | `/series/{ticker}`, `/markets` (cursor paginated) | `fetch_kalshi.py` |

Quick try:

```python
from pm_options_arb import fetch_deribit, fetch_polymarket, fetch_kalshi
fetch_deribit.fetch_options()      # ~960 rows
fetch_polymarket.fetch_markets()   # ~100+ rows
fetch_kalshi.fetch_markets()       # ~300 rows
```

### The three venues do not measure the same "BTC price"

This matters a lot for the comparison, so it is worth stating up front:

| Venue | Settles on | When |
|---|---|---|
| Deribit | Deribit BTC index (multi-exchange BTC/USD), 30 minute average | 08:00 UTC on expiry day |
| Polymarket daily | Binance BTC/USDT 1-minute candle close | 12:00 noon ET |
| Polymarket hourly | Binance BTC/USDT 1-hour candle close | the hour in the title |
| Kalshi KXBTCD | CF Benchmarks BRTI (BTC/USD), 60 second average | e.g. 5 PM ET, or hourly |

So a Polymarket noon contract and a Deribit 08:00 UTC option on the same day
are 4 to 5 hours apart, and on different price sources (USDT vs USD). The
pricing step interpolates the option smile in time to each market's exact
resolution moment; the source difference (basis) remains a limitation.

### Fees (to be applied in the comparison step)

- Polymarket: taker fee = shares x rate x p x (1 - p), paid in USDC, makers
  pay nothing. Each market reports its own `rate` (0.01 for these markets).
- Kalshi: the series reports `fee_type = quadratic`, `fee_multiplier = 1`. The
  official fee schedule PDF still needs to be checked for the exact coefficient.
- Deribit: only relevant if hedging; not needed to read probabilities.

### Rate limits and errors

Every request goes through `http.py`: 20 second timeout, retries with
exponential backoff (1s, 2s, 4s, 8s) on HTTP 429, 5xx and network errors, and
a single `FetchError` when it finally gives up. A snapshot makes about ten
requests in total, well under every venue's documented limit.

## Method, assumptions, limitations, findings

To be written as each piece is built.
