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
- [x] Comparison (matching, gaps after fees and spread, plots)
- [x] Validation tests (92)
- [x] Early findings (2.3 hours of data; see [Findings](#findings))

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

## Learn by poking at it: the walkthrough notebook

[`notebooks/01_walkthrough.ipynb`](notebooks/01_walkthrough.ipynb) follows one
real snapshot through the whole pipeline: option prices to implied vols, the
SVI fit, the butterfly check, the implied distribution, P(BTC above K), time
interpolation, and the comparison with Polymarket, with plain-language
explanations, cells to change and rerun, and exercises at the end. It is
saved with its outputs, so GitHub shows it fully rendered.

```bash
# one-time: register the project's Python as a Jupyter kernel
.venv/Scripts/python -m ipykernel install --prefix .venv --name pm-options-arb --display-name "Python (pm-options-arb)"
# then
.venv/Scripts/python -m jupyter lab
```

Pick the "Python (pm-options-arb)" kernel. Start Jupyter through the
project's Python as shown: if another Python on the machine also has Jupyter
installed, the plain `jupyter` command may start that one, which cannot see
this project's code.

## Layout

```
src/pm_options_arb/   library code (fetchers, pricing, comparison, backtest)
data/snapshots/       timestamped parquet snapshots (not committed)
data/remote/          clone of the cloud data branch (not committed)
data/history/         cached historical API responses (not committed)
notebooks/            the guided walkthrough
reports/              summary tables and figures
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

### Fees

- Polymarket: taker fee = shares x rate x p x (1 - p), paid in USDC, makers
  pay nothing. Each market reports its own `rate` (0.01 for these markets).
  Source: docs.polymarket.com "Trading fees".
- Kalshi: taker fee = 0.07 x M x C x p x (1 - p), rounded up to a centicent
  ($0.0001), where C is the number of contracts and M the series multiplier
  (1 for KXBTCD). That is 1.75 cents per contract at p = 0.5. Source: Kalshi's
  fee schedule PDF, "General Trading Fees", effective 2026-07-07; a test
  reproduces every row of its fee table. **Maker fees are zero here:** the
  maker formula is 0.0175 x M_maker x C x p x (1 - p), but M_maker defaults to
  0 and KXBTCD is not on the non-standard list, so resting limit orders that
  get filled later pay nothing. Our edges assume taking liquidity.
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

`pytest` runs 92 tests (fetchers, logger, pricing, comparison, fees). The key
pricing ones:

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

## Comparison: does the gap survive fees and spreads? (`compare.py`)

```bash
git -C data/remote pull                      # latest cloud snapshots
.venv/Scripts/python -m pm_options_arb.report  # about 3 seconds per snapshot
```

This writes `data/comparison.parquet` (one tidy row per snapshot and market),
`reports/summary.md` (the tables) and three figures in `reports/figures/`.

For every snapshot and every open market:

1. **Convert the strike into Deribit's dollars.** Polymarket settles on
   Binance BTC/USDT, which trades about $60 above USD prices because USDT is
   worth slightly less than $1. We measure the ratio Deribit index / Binance
   price at each snapshot (`fetch_spot.py`) and multiply the strike by it.
   Kalshi's BRTI is approximated by the Coinbase and Kraken average. Snapshots
   from before the spot feed existed use 0.999 and 1.0 (flagged `assumed`).
2. **Model probability** at that strike and the market's exact resolution time.
3. **Edges, using bid and ask, never the last trade.** Buying YES at the ask
   earns `p - ask - fee` on average; selling YES at the bid (the same as
   buying NO) earns `bid - p - fee`. The better of the two is `best_edge`.
4. **Conservative edge.** The model has its own error bar: the options'
   bid-ask spread (about half a vol point either way) and leftover basis
   (a $25 buffer). `best_edge_cons` uses the end of that band least
   favourable to the trade. **A gap counts only if `best_edge_cons` is at
   least 1 cent.** The report also shows $0 and $50 buffers.
5. **Contested markets only** (mid between 5% and 95%). In near-certain
   markets the tick size (0.1 or 1 cent) creates fake "edges" that would tie
   up almost $1 per contract to earn a fraction of a cent.

Note what a positive edge means: the two markets disagree by more than the
prediction market's trading costs. It is an expected value under the
options market's probability, not a riskless arbitrage. Locking it in would
need a Deribit hedge (more spread and fees), and the risk-neutral probability
is not the real-world one.

## Live forward test (`settle.py`)

```bash
.venv/Scripts/python -m pm_options_arb.settle   # also runs as part of the report
```

The cleanest test of the strategy, because nothing is reconstructed: the
logger recorded the real bid, ask and model every 10 minutes. Once a market
resolves, we fetch its outcome from the venue (kept in `data/outcomes.parquet`;
the venues keep results permanently, so this can run any time later) and
score the **first** snapshot where the conservative edge reached 1 cent,
which is when someone following the rule would have traded. It also compares
the Brier score of market and model 24 hours before resolution. This needs
weeks of logging before it says anything; the report includes it
automatically.

## Historical backtest and calibration (`backtest.py`)

```bash
.venv/Scripts/python -m pm_options_arb.backtest             # build dataset (hours, cached) + report
.venv/Scripts/python -m pm_options_arb.backtest --no-build  # report only, seconds
```

The live logger only started on 2026-11-28, so to test the idea on years of
data we rebuild the past:

- **Markets** (`history.py`): every daily Kalshi 5pm ET BTC event since
  June 2024 and every daily Polymarket "Bitcoin above ___" event since
  August 2025, with each market's real outcome. Prices at entry: Kalshi's
  hourly candles (last bid and ask in the hour ending at entry) and
  Polymarket's price history (a single price, so we assume 1 cent of
  spread each side and test 0.5 and 1.5 too).
- **Option surfaces** (`hist_surface.py`): Deribit does not publish old
  order books, but it does publish every trade. For each entry time we take
  the 4 hours of option trades **before** it, convert each trade's mark
  price to an implied vol, fit SVI per expiry as in the live system, and
  get the forward from dated futures. Checked against the live surface,
  this matches to about 0.5 to 0.8 cents. Only data from before the entry
  time is used, so there is no peeking at the future.
- **Entries** at 24 and 6 hours before resolution (declared up front), plus
  12 and 3 hours (added after the first results, so they are shown but
  never used to choose settings).

**In-sample and out-of-sample.** If you try 60 settings and keep the best,
the best one looks good partly by luck. So we split time: settings are
chosen only on data before 2026-08-01 (in-sample), then that one choice is
scored on the unseen months after (out-of-sample). Only the out-of-sample
number counts as evidence. The report also prints every setting's
out-of-sample result, so a lucky pick cannot hide.

**Calibration.** Before asking "can we profit", ask "who forecasts better".
The *Brier score* is the average of (forecast - outcome)^2, where outcome is
1 or 0; lower is better, and always saying 50% scores 0.25. The
*calibration slope* asks whether forecasts are too timid (slope above 1:
things priced at 10% happen less than 10% of the time) or too bold (below 1).

**A model-free benchmark.** Betting markets are known to overprice long
shots (the *favorite-longshot bias*). A rule that just sells every long
shot (mid 5 to 20 cents) needs no options model at all. If the model rule
does no better than that, the model is not adding anything.

### Backtest results

About 53,000 market observations (four entry times) on about 850
resolution days (June 2024 to November 2026). Full tables: `reports/backtest.md`.

![Calibration](reports/figures/calibration.png)

1. **Market and model forecast equally well.** 24 hours out, the Brier
   scores differ by under 0.001 on both venues, and the 95% interval
   includes zero. Both curves sit close to the diagonal. Averaging the two
   is marginally better than either.
2. **Six hours out, Kalshi overprices long shots.** Its calibration slope
   is 1.22: contracts with a mid near 9 cents settled YES only 5.7% of the
   time (the model said 6.7%). Here the model's Brier score is slightly
   better than the market's (difference 0.0006, interval 0.0000 to 0.0013).
3. **Trading 24 hours out loses money on both venues.** Almost every
   setting is negative or flat, in-sample and out-of-sample. The disagreement
   seen at that range (finding 4 below) has not historically paid.
4. **Polymarket at 6 hours: looked great, then failed out-of-sample.** The
   in-sample pick earned 11.1 cents per trade (daily t-statistic 3.55); on
   the unseen months it earned 1.9 cents (t 0.4, interval -7.5 to +11.4).
   This is exactly what the split is for.
5. **Kalshi at 6 hours: held up out-of-sample, but the benchmark explains
   most of it.** The in-sample pick (edge at least 2 cents, $50 buffer)
   earned 6.8 cents per trade in-sample and 6.9 out-of-sample (59 trades on
   27 days, t 2.07, interval 1.1 to 12.9 cents). All 15 Kalshi 6-hour
   settings were profitable out-of-sample. Most of the profit comes from
   selling long shots. In-sample, blindly selling every long shot earned
   only 0.6 cents, so the model added real value there. Out-of-sample,
   the blind rule earned 6.2 cents (t 3.0), as much as the model. Those
   four months happened to reward selling long shots, so they cannot tell
   model skill apart from the bias.

   A closer look does show the model picking the right long shots. Of
   about 980 long shots at 6 hours, the model chose 117 to sell: YES
   happened once (the market price implied about 12). The 864 it skipped
   earned 0.4 cents. The picks had tighter spreads than the skipped ones
   (2 cents against 4), so stale quotes do not explain it.
6. **But the neighbouring entry times do not confirm it.** A real effect
   should fade gradually as the entry time moves. Instead, with the same
   settings, Kalshi at 12 hours earned 5.1 cents in-sample and lost 4.0
   out-of-sample, and at 3 hours earned 2.3 and lost 5.7. The model-picked
   long shots are about break-even at 12 and 3 hours. A result that only
   appears at one entry time is a classic sign of luck.
7. **Limit orders lose to adverse selection.** Posting at the quote (no fee,
   no spread) instead of taking it: at 6 hours in-sample, the posted orders
   would have earned 4.4 cents each if all had filled, but the half that
   actually filled lost 2.4 cents. Orders get filled mostly when the price
   is about to move against them. Out-of-sample, maker results are small
   and not distinguishable from zero.
8. **The money is small.** One contract per signal makes $4 over four
   months. Historical candles carry no order sizes, so capacity is unknown;
   the live logger records sizes, and the forward test will measure it.

**Verdict:** no robust edge. Kalshi at 6 hours is the only rule that
survived out-of-sample, and the model does seem to pick overpriced long
shots there, but the effect vanishes at 12 and 3 hours and rests on very
few losses. Treat it as a hypothesis for the live forward test (it is
pre-registered in `settle.CANDIDATE`), not as a strategy.

![Backtest P&L](reports/figures/backtest_pnl.png)

## Findings

These are the live-snapshot findings. The historical backtest results are
in the section above.

**Early and thin: 8 snapshots over 2.3 hours on one Saturday night
(2026-11-28, 04:17 to 06:34 UTC), about 3,200 market observations.** These
are first impressions to test with more data, not conclusions. Full tables:
`reports/summary.md`. The backtest (finding 3 above) says the gaps seen
24+ hours out have not paid historically, so read finding 4 here with that
in mind.

![Model vs market](reports/figures/model_vs_market.png)

1. **The two markets broadly agree.** Plotted against each other, the points
   hug the diagonal: for contested markets 12+ hours out, the typical
   disagreement is 1 to 2.5 cents.

2. **But the disagreement has a consistent shape on both venues.** Compared
   with options, prediction markets:
   - put **less** probability on BTC finishing above strikes below and at
     the forward (gap of -0.7 to -2.4 cents on Kalshi, -1.8 to -3.9 cents on
     Polymarket), and
   - put **more** on BTC finishing above strikes 3% or more above the
     forward (+1.2 to +2.0 cents on both).

   Equivalently, the market's median BTC price at resolution sits **$54 to
   $303 below** the options-implied median on average (range $20 to $343),
   more for later dates. A plausible
   reading: prediction markets price a roughly symmetric distribution around
   the current forward, while the options smile (higher vol for low strikes)
   implies a risk-neutral median *above* the forward. The richer right tail
   also fits the well-known longshot bias in betting markets.

3. **Kalshi: the gap does not survive costs.** For markets 12+ hours out,
   the typical gap (1.6 cents) is smaller than spread plus fee (half-spread
   0.5 cents plus about 1.1 cents of fee). With the model's uncertainty band,
   0% to 1.2% of observations clear 1 cent, though there is plenty of size
   (about 3,400 contracts at the best price).

4. **Polymarket: small gaps do survive, at small size.** Polymarket's fee is
   about 7 times lower than Kalshi's. For daily markets more than 2 days out,
   41% of observations have a conservative edge of at least 1 cent (36% with
   a $50 basis buffer). The typical surviving edge is 1.6 to 2.4 cents, but
   the best quote holds only about 125 to 200 shares ($60 to $190), so the
   expected value per market per snapshot is a few dollars.

5. **Markets resolving within 2 hours look wildly mispriced, but that is
   mostly the model's limits.** Gaps there reach 10 to 45 cents. These are
   Polymarket's and Kalshi's hourly markets, which resolve before Deribit's
   first daily expiry (08:00 UTC). In this range, $100 of settlement basis
   moves the probability by 13 to 23 cents, the model spreads variance evenly
   over a quiet overnight hour, and Polymarket's hourly books are thin
   (median spread 78 cents). We do not count these as findings.

![Gap vs time to resolution](reports/figures/gap_vs_time_to_expiry.png)

![Gap over time](reports/figures/gap_over_time.png)

## Assumptions and limitations

- **Risk-neutral, not real-world.** Option-implied probabilities price risk;
  they include a risk premium (crash protection is expensive). A gap against
  prediction markets can be a risk premium rather than a mispricing.
- **Settlement basis.** Deribit, Kalshi (CF BRTI) and Polymarket (Binance
  BTC/USDT) settle on different prices and averaging windows. We convert at
  the snapshot's ratio, which assumes the basis does not change before
  resolution. BRTI is approximated by Coinbase and Kraken.
- **Flat time.** Interpolation assumes every hour is equally volatile. BTC
  vol is higher in US hours and lower on weekends.
- **Short horizons.** Under 2 hours, the model is extrapolating before
  Deribit's first expiry, and basis dominates. Treat with suspicion.
- **Liquidity.** We only use the best quote's size. Larger trades would walk
  the book and pay more.
- **Not a hedged strategy.** Edges ignore the cost of hedging on Deribit and
  the capital locked until resolution.
- **Tiny sample.** One quiet weekend night. Patterns may change with BTC
  volatility, news, and time of day.
- **r = 0.** Matches Deribit's own convention; the carry is inside F.
- **Backtest reconstruction.** Past surfaces come from trades, not order
  books; Polymarket's past bid and ask are assumed; Kalshi's are the last
  quote in an hour; today's fee schedule is applied to all history; no
  order sizes. The out-of-sample period is only four months.

## What to improve next

1. **Collect more data.** Rerun the report after one to two weeks of
   10-minute snapshots, across weekdays and weekends.
2. **Test a maker (limit order) version.** Both venues charge makers nothing
   on these markets. Posting at a better price than the current quote avoids
   both the fee and the spread, but it only fills when someone chooses to
   trade against you, which tends to happen just before the price moves
   against you ("adverse selection"). The backtest data can estimate this.
3. ~~**Settle the markets.**~~ Done: `settle.py` (live forward test) and
   `backtest.py` (historical calibration and backtest), see above.
9. ~~**Separate the model from the long-shot bias.**~~ Done (see the
   backtest results): the model picks better long shots at 6 hours, but
   12 and 3 hour entries do not confirm it. A Deribit hedge (item 4) is not
   possible statically: every Deribit option expires at 08:00 UTC, so none
   matches a 5pm ET or noon ET resolution.
4. **Price the hedge.** Replicate each digital with a Deribit call spread at
   bid/ask to turn the expected-value edge into a hedged, executable one.
5. **Use order book depth**, not just the best quote, to size each edge.
6. **Time-of-day volatility.** Weight the time interpolation by typical
   intraday BTC volatility, which matters most for hourly markets.
7. ~~**Faster refits.**~~ Partly done: each snapshot's comparison is cached
   (`data/comparison_cache/`), so only new snapshots are fitted. Warm-starting
   fits from the previous snapshot (`fit_svi(init=...)`) would speed up the
   first run further.
8. **Compact the data branch** into one file per day to keep the repo small.
