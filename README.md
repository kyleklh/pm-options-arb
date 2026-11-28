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
- [ ] Fetchers (Deribit, Polymarket, Kalshi)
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

## Method, data sources, assumptions, limitations, findings

To be written as each piece is built.
