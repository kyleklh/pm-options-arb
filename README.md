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
- [x] Snapshot logger (run every 10 minutes by a scheduler)
- [x] Pricing (SVI smile fit, digital probabilities, expiry interpolation)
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

## Snapshot logger

```bash
.venv/Scripts/python -m pm_options_arb.logger              # all feeds
.venv/Scripts/python -m pm_options_arb.logger --feeds kalshi
```

Each run fetches all three feeds once, saves one parquet file per feed under
`data/snapshots/<feed>/date=YYYY-MM-DD/`, appends a status line to
`data/snapshots/runs.jsonl`, and exits. A failing feed is logged (to
`logs/logger.log`) and skipped; the others are still saved. Exit code is 1
only if every feed failed. One run is about 120 KB on disk.

Load the data back:

```python
from pm_options_arb.storage import load_snapshots, load_runs
deribit = load_snapshots("deribit")          # all snapshots, with snapshot_time
kalshi = load_snapshots("kalshi", start="2026-11-28")
load_runs()                                  # one row per run: gaps and failures
```

### Scheduling every 10 minutes

A scheduler starts the logger on a timetable. On Linux/macOS that is `cron`
(`*/10 * * * *` means "every 10th minute"). On Windows it is Task Scheduler:

```
schtasks /Create /TN "pm-options-arb logger" /SC MINUTE /MO 10 /TR "C:\path\to\pm-options-arb\.venv\Scripts\python.exe -m pm_options_arb.logger"
```

A local scheduler only runs while the computer is on and awake.

### Running in the cloud for free: GitHub Actions + cron-job.org

`.github/workflows/snapshot.yml` runs the logger on GitHub's servers and
commits each snapshot to a separate `data` branch, so your computer can be
off. Free and unlimited for **public** repos.

Why two services: GitHub's built-in schedule is low priority and often starts
5 to 20 minutes late or skips runs. cron-job.org is a free timer that calls
GitHub's API every 10 minutes to start the workflow on demand, and those runs
begin within seconds. The workflow also keeps an hourly GitHub schedule as a
backup in case cron-job.org stops.

One-time setup:

1. **Create the GitHub repo.** On github.com, create a new **public**,
   empty repo named `pm-options-arb` (no README, no license). Then push:
   ```bash
   git remote add origin https://github.com/<you>/pm-options-arb.git
   git push -u origin main data
   ```
2. **Test one run.** On GitHub: Actions tab, "snapshot", "Run workflow". It
   should finish in about a minute and add files to the `data` branch. This
   also confirms all three APIs answer from GitHub's (US) servers.
3. **Make a token for cron-job.org.** GitHub: Settings, Developer settings,
   Personal access tokens, Fine-grained tokens, Generate new token.
   - Repository access: *Only select repositories*, choose `pm-options-arb`.
   - Permissions: *Actions: Read and write*. Nothing else.
   - Set an expiry (e.g. 1 year) and note the date to renew it.

   This token can only start and read workflows in this one repo, so if it
   ever leaked the damage would be limited to someone triggering extra
   snapshots. Never commit it to the repo.
4. **Create the cron-job.org job.** Sign up (free), then Create cronjob:
   - URL: `https://api.github.com/repos/<you>/pm-options-arb/actions/workflows/snapshot.yml/dispatches`
   - Schedule: every 10 minutes
   - Advanced: request method `POST`
   - Headers:
     - `Authorization: Bearer <your token>`
     - `Accept: application/vnd.github+json`
     - `X-GitHub-Api-Version: 2022-11-28`
   - Request body: `{"ref":"main"}`

   A successful call returns HTTP 204 (no content). Check that new runs
   appear in the Actions tab.

Getting the data onto your machine:

```bash
# first time
git clone --branch data --single-branch https://github.com/<you>/pm-options-arb.git data/remote
# later, to update
git -C data/remote pull
```

```python
from pathlib import Path
from pm_options_arb.storage import load_snapshots, load_runs
base = Path("data/remote/snapshots")
kalshi = load_snapshots("kalshi", base=base)
load_runs(base=base)   # spot gaps and failures
```

Things to know:
- Each run adds about 120 KB, so roughly 500 MB per month on the `data`
  branch. That is fine for a few months; later we will combine each day's
  files into one to keep the repo small.
- GitHub turns off scheduled workflows in public repos after 60 days with no
  repo activity. The snapshot commits count as activity, so this should not
  trigger while it is running.
- If every feed fails in a run, the job is marked failed and GitHub emails
  you. Partial failures are only recorded in `runs.jsonl`.

## Method: from option prices to P(BTC > K at time T)

```python
from pm_options_arb.storage import load_snapshots
from pm_options_arb.surface import fit_surface

d = load_snapshots("deribit")
snap = d[d.snapshot_time == d.snapshot_time.max()]   # one snapshot
surf = fit_surface(snap)                            # about 2 seconds
surf.diagnostics()                                  # fit quality per expiry
surf.prob_above([58_000, 60_000, 62_000], "2026-12-01 17:00Z")
```

### Step 1: quotes to implied volatilities (`bs.py`, `surface.prepare_quotes`)

Every option price can be translated into an implied volatility: the sigma
that makes the Black-Scholes formula give that price. We use the forward
version of the formula (Black-76), because Deribit quotes each expiry
against its own forward price F, which already contains interest rates and
the futures basis. We use r = 0 and a 365 day year.

Deribit quotes in BTC, so we convert to USD first: USD price = BTC price x F.
We checked this convention: Deribit's own mark prices match Black-76 / F to
within one price tick (median error 0.0000085 BTC).

We convert both the bid and the ask into implied vols, and keep only
out-of-the-money options (puts below F, calls above F): they are the liquid
ones, and in-the-money options carry the same information with wider spreads.

### Step 2: a smooth, arbitrage-free smile per expiry (`svi.py`)

Raw implied vols are noisy. We fit the SVI model, five parameters describing
total variance w = sigma^2 T as a function of log-moneyness k = ln(K/F):

    w(k) = a + b ( rho (k - m) + sqrt((k - m)^2 + sigma^2) )

The fit minimizes the error to the mid implied vols, weighting each quote by
1 / (its bid-ask spread), so tight quotes count more. Then it checks:

- **Butterfly arbitrage:** option prices must be convex in strike, which is
  the same as the implied probability density being non-negative. Gatheral
  and Jacquier's function g(k) must be >= 0 everywhere; we check it on a wide
  grid.
- **Lee's wing bound:** the smile's wings cannot rise faster than slope 2.
- **Minimum variance >= 0.**

If the quick unconstrained fit breaks any check, it is refit with all three
imposed as constraints, giving the closest arbitrage-free smile.

### Step 3: smile to probability (`probability.py`)

A call spread between strikes K and K + h, scaled by 1/h, pays 1 if BTC ends
above K. So the price of that "digital" bet is -dC/dK, and with r = 0 that
price is the probability: **P(S_T > K) = -e^{rT} dC/dK**.

If implied vol were flat, this would be the textbook N(d2). With a smile,
vol changes with strike and the chain rule adds a correction:

    P(S_T > K) = N(d2) - phi(d2) * w'(k) / (2 sqrt(w))

All of it comes from the fitted smile, so the derivative is smooth. The
correction is large: on Nov 28, for "BTC above $58,000 on Dec 1", N(d2)
alone gives 0.748 while the full formula gives 0.821. BTC's negative skew
(vol higher for low strikes) moves probability toward the middle and the left
tail.

### Step 4: matching each market's resolution time (`surface.py`)

Deribit options expire at 08:00 UTC. Polymarket daily markets resolve at
noon ET (17:00 UTC in winter), Kalshi at 5 PM ET (22:00 UTC) or hourly.
We interpolate **total variance** linearly in time at fixed log-moneyness
between the two neighbouring expiries, and the forward linearly in ln F.
Total variance is the right thing to interpolate: it is the accumulated
uncertainty up to T, it is 0 at T = 0, and it must grow with T. We check
that it does (no calendar arbitrage between neighbouring expiries). Before
the first expiry we interpolate from 0; after the last we extrapolate and
flag it.

### Validation

`pytest` runs 57 tests. The key ones:

| Test | What it proves |
|---|---|
| `test_flat_smile_recovers_black_scholes_digital` | With no smile, P equals the Black-Scholes digital N(d2) exactly |
| `test_skewed_smile_matches_finite_difference_of_calls` | The analytic P agrees with brute-force -dC/dK from call prices |
| `test_density_matches_second_derivative_of_calls` | The SVI density equals d2C/dK2 (Breeden-Litzenberger) |
| `test_density_integrates_to_one_and_has_mean_forward` | Total probability is 1 and E[S_T] = F |
| `test_vogt_smile_has_butterfly_arbitrage` | The check catches a known arbitrageable smile |
| `test_fit_removes_arbitrage_from_bad_input` | The constrained fit returns an arbitrage-free smile even from bad quotes |
| `test_end_to_end_recovers_true_probabilities` | Synthetic Deribit quotes from a known smile give back the true probabilities |
| `test_implied_vol_round_trip`, `test_put_call_parity` | The Black-76 building blocks are right |

`Surface.diagnostics()` repeats the density checks on real data. On the first
real snapshot (Nov 28, 13 expiries), every expiry passed the butterfly check,
there was no calendar arbitrage, the density integrated to 1.0000 with mean
F, and the fit errors were 0.06 to 1.0 vol points, with 91% to 100% of fitted
vols inside the bid-ask spread.

A lesson from that check: integrating the density over only +-12 at-the-money
standard deviations captures just 99.7% to 99.9% of the probability. BTC's
implied distribution has much fatter tails than a normal distribution.

## Assumptions and limitations (so far)

- **Risk-neutral, not real-world.** Option-implied probabilities price risk;
  they include a risk premium (crash protection is expensive). A gap against
  prediction markets can be a risk premium rather than a mispricing.
- **Settlement basis.** Deribit, Kalshi (CF BRTI) and Polymarket (Binance
  BTC/USDT) settle on different prices and averaging windows. Near expiry,
  a few dollars of basis can move a probability a lot.
- **Flat time.** Interpolation assumes every hour is equally volatile. BTC
  vol is higher in US hours and lower on weekends.
- **Very short expiries** (hours) have few quotes and wide spreads; their
  fits are the least reliable.
- **r = 0.** Matches Deribit's own convention; the carry is inside F.

## Findings

To be written after the comparison step.
