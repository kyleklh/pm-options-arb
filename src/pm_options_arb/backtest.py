"""Historical calibration test and strategy backtest.

    python -m pm_options_arb.backtest            # build data (cached) + report
    python -m pm_options_arb.backtest --no-build # report from the saved dataset

Two questions
-------------
1. Calibration: when a market (or the options model) said "30%", did BTC
   finish above the strike about 30% of the time? We check prediction
   market prices and options-implied probabilities against what actually
   happened, over every resolved daily market since August 2025 (Polymarket)
   and June 2024 (Kalshi).

2. Strategy: at a fixed time before resolution, trade every market whose
   conservative edge (the gap that survives spread, fee and model
   uncertainty, see compare.py) is above a threshold, hold until it
   resolves, and add up the real profit and loss.

The dataset
-----------
One row per (market, entry time). Entry times are 24 and 6 hours before
resolution. For each row we record the market's price at entry, the model
probability from a Deribit surface rebuilt from that moment's trades
(hist_surface.py), the model band, and the actual outcome.

- Kalshi: real YES bid and ask from hourly candles.
- Polymarket: the historical API only gives one price, not a bid and ask, so
  we assume a spread around it (`half_spread`, 1 cent each side by default;
  the live data shows median spreads of 1 to 2 cents for these markets).
- Strikes are converted to Deribit-index dollars at entry (Polymarket: by
  the Deribit index / Binance BTC/USDT ratio at that minute).
- Kalshi strikes: only those within 5% of the BTC index at entry, thinned to
  at most 12 evenly spaced ones, chosen using the price at entry, never the
  outcome. (Kalshi lists up to 190 strikes per day; far ones are near-certain
  and add nothing, and every strike costs an API request.)
- Rows where the resolution time is beyond the last Deribit expiry that
  traded are dropped rather than extrapolated.

Avoiding fooling ourselves
--------------------------
- In-sample / out-of-sample split by date (SPLIT_DATE). Settings are chosen on
  in-sample data only, by one pre-declared rule (the t-statistic of daily
  profit), then frozen and run once on out-of-sample data. The full
  out-of-sample grid is also shown, so a lucky pick cannot hide.
- All strikes on the same day settle on the same BTC price, so they are not
  independent bets. Statistics are computed per day, and confidence intervals
  resample whole days (a "block bootstrap").
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import history as H
from . import storage
from .compare import kalshi_fee, polymarket_fee
from .hist_surface import surface_from_trades

log = logging.getLogger(__name__)

DATASET = storage.ROOT / "data" / "backtest_dataset.parquet"
REPORTS = storage.ROOT / "reports"

ENTRY_HORIZONS_H = (24, 12, 6, 3)
# The settings that count are chosen only among the horizons declared before
# any result was seen. 12 and 3 hours were added afterwards to see whether the
# edge changes smoothly with time; they are reported but never chosen.
PREDECLARED_HORIZONS_H = (24, 6)
MAKER_WINDOW_H = 2.0   # how long a resting limit order waits for a fill
SPLIT_DATE = pd.Timestamp("2026-08-01", tz="UTC")   # declared before seeing results
BUFFERS_USD = (0.0, 25.0, 50.0)
THRESHOLDS = (0.005, 0.01, 0.02, 0.03, 0.05)
POLY_HALF_SPREAD = 0.01
KALSHI_STRIKE_RANGE = 0.05
KALSHI_MAX_STRIKES = 12
CONTESTED = (0.05, 0.95)
MAX_SPREAD = 0.10   # ignore books wider than 10 cents (no real market)
MIN_IS_TRADES, MIN_IS_DAYS = 50, 20


# ================================================================ dataset

def _price_rows_polymarket(g: pd.DataFrame, t: pd.Timestamp, index_t: float) -> pd.DataFrame:
    binance = H.binance_close(t)
    ratio = index_t / binance if binance else 0.999
    out = g.copy()
    out["price"] = [H.value_at(H.polymarket_history(tok, res), t, "price")
                    for tok, res in zip(g["yes_token_id"], g["resolution_time"])]
    out["yes_bid"] = np.nan  # derived from price and the assumed spread later
    out["yes_ask"] = np.nan
    out["basis_ratio"] = ratio
    return out


def _price_rows_kalshi(event_ticker: str, t: pd.Timestamp, index_t: float) -> pd.DataFrame:
    m = H.kalshi_event_markets(event_ticker)
    if m.empty:
        return m
    # Strikes within 5% of the index at entry, thinned to at most
    # KALSHI_MAX_STRIKES evenly spaced ones (selection uses only entry-time data).
    m = m[np.abs(m["strike"] / index_t - 1) <= KALSHI_STRIKE_RANGE].sort_values("strike")
    step = max(1, int(np.ceil(len(m) / KALSHI_MAX_STRIKES)))
    m = m.iloc[::step].copy()
    bids, asks, highs, lows = [], [], [], []
    for tk, api, res in zip(m["market_id"], m["api"], m["resolution_time"]):
        c = H.kalshi_candles(tk, api, res)
        b = H.value_at(c, t, "yes_bid", max_age_h=1.5)
        a = H.value_at(c, t, "yes_ask", max_age_h=1.5)
        bids.append(b if b and b > 0 else np.nan)
        asks.append(a if a and a < 1 else np.nan)
        # Trades AFTER entry, used only to decide whether a resting limit
        # order would have been filled (maker test), never to make a signal.
        after = c[(c["time"] > t) & (c["time"] <= t + pd.Timedelta(hours=MAKER_WINDOW_H))]
        highs.append(after["trade_high"].max())
        lows.append(after["trade_low"].min())
    m["yes_bid"], m["yes_ask"] = bids, asks
    m["trade_high_after"], m["trade_low_after"] = highs, lows
    m["price"] = (m["yes_bid"] + m["yes_ask"]) / 2
    m["basis_ratio"] = 1.0
    return m


def _one_entry(task: tuple) -> pd.DataFrame | None:
    """Everything for one (venue, resolution time, horizon)."""
    venue, res, horizon, payload = task
    t = res - pd.Timedelta(hours=horizon)
    try:
        surf = surface_from_trades(H.deribit_option_trades(t), H.deribit_future_trades(t, 5), t)
        if surf is None:
            return None
        rows = (_price_rows_polymarket(payload, t, surf.spot) if venue == "polymarket"
                else _price_rows_kalshi(payload, t, surf.spot))
        if rows.empty:
            return None
        rows = rows.copy()
        rows["strike_model"] = rows["strike"] * rows["basis_ratio"]
        p = surf.prob_above(rows["strike_model"].to_numpy(), res)
        if p["interp"].iloc[0] == "extrapolated":
            return None
        rows["model_p"] = p["prob_above"].to_numpy()
        rows["model_p_flat"] = p["prob_above_flat"].to_numpy()
        rows["interp"] = p["interp"].iloc[0]
        rows["forward"] = p["forward"].iloc[0]
        for b in BUFFERS_USD:
            band = surf.prob_band(rows["strike_model"].to_numpy(), res, strike_shift=b)
            rows[f"p_lo_b{b:g}"] = band["prob_lo"].to_numpy()
            rows[f"p_hi_b{b:g}"] = band["prob_hi"].to_numpy()
        rows["entry_time"] = t
        rows["horizon_h"] = horizon
        rows["spot_at_entry"] = surf.spot
        rows["n_expiries_fit"] = len(surf.slices)
        return rows.drop(columns=[c for c in ("yes_token_id", "question", "api") if c in rows])
    except Exception as e:  # one bad day must not stop a two hour build
        log.warning("entry %s %s -%sh failed: %s", venue, res, horizon, e)
        return None


def build_dataset(horizons=ENTRY_HORIZONS_H, workers: int = 4,
                  end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Fetch (or read from cache) everything and assemble the dataset."""
    end = end or pd.Timestamp.now(tz="UTC").floor("D")
    poly = H.polymarket_daily_markets()
    poly = poly[poly["resolution_time"] < end]
    kev = H.kalshi_daily_events()
    kev = kev[kev["resolution_time"] < end]
    tasks = []
    for res, g in poly.groupby("resolution_time"):
        tasks += [("polymarket", res, h, g) for h in horizons]
    for _, ev in kev.iterrows():
        tasks += [("kalshi", ev["resolution_time"], h, ev["event_ticker"]) for h in horizons]
    log.warning("Building %d entry points (%d Polymarket days, %d Kalshi days)",
                len(tasks), poly["resolution_time"].nunique(), len(kev))
    parts, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one_entry, task) for task in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r is not None and not r.empty:
                parts.append(r)
            if i % 50 == 0 or i == len(tasks):
                log.warning("  %d/%d entry points done (%.0f s)", i, len(tasks), time.time() - t0)
    ds = pd.concat(parts, ignore_index=True)
    ds["resolution_date"] = ds["resolution_time"].dt.floor("D")
    ds["sample"] = np.where(ds["resolution_time"] < SPLIT_DATE, "in_sample", "out_of_sample")
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(DATASET, index=False)
    return ds


# ================================================================ calibration

def with_quotes(ds: pd.DataFrame, half_spread: float = POLY_HALF_SPREAD) -> pd.DataFrame:
    """Fill Polymarket bid/ask from the single historical price."""
    d = ds.copy()
    pm = d["venue"].eq("polymarket")
    d.loc[pm, "yes_bid"] = (d.loc[pm, "price"] - half_spread).clip(lower=0.001)
    d.loc[pm, "yes_ask"] = (d.loc[pm, "price"] + half_spread).clip(upper=0.999)
    d["mid"] = (d["yes_bid"] + d["yes_ask"]) / 2
    # A book like 0.01 bid / 0.99 ask means nobody is really quoting (common
    # on Kalshi in 2024 a day before resolution); its mid is meaningless.
    ok = (d["yes_bid"].notna() & d["yes_ask"].notna() & d["model_p"].notna()
          & ((d["yes_ask"] - d["yes_bid"]) <= MAX_SPREAD))
    return d[ok]


def brier(p, y) -> float:
    """Average squared error of a probability forecast; 0 is perfect, and
    always saying 50% scores 0.25."""
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def calibration_slope(p, y) -> tuple[float, float]:
    """Fit P(YES) = logistic(a + b * logit(p)). Perfect calibration is a = 0,
    b = 1. b > 1 means the forecasts are too timid: outcomes are more extreme
    than the prices say, so cheap longshots are overpriced and favourites
    underpriced (the "longshot bias"). b < 1 means the forecasts are too bold."""
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    x = np.log(p / (1 - p))

    def nll(ab):
        z = ab[0] + ab[1] * x
        return float(np.sum(np.logaddexp(0, z) - y * z))

    a, b = minimize(nll, [0.0, 1.0], method="BFGS").x
    return float(a), float(b)


def block_bootstrap(df: pd.DataFrame, stat, n: int = 2000, seed: int = 0,
                    day_col: str = "resolution_date") -> tuple[float, float]:
    """95% interval for stat(df) by resampling whole days with replacement."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(day_col)]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(stat(pd.concat([groups[i] for i in pick])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def calibration_summary(ds: pd.DataFrame, horizon: int = 24) -> pd.DataFrame:
    d = with_quotes(ds)
    d = d[d["horizon_h"] == horizon]
    rows = []
    for venue, g in d.groupby("venue"):
        bm, bp = brier(g["mid"], g["outcome"]), brier(g["model_p"], g["outcome"])
        diff_ci = block_bootstrap(g, lambda x: brier(x["mid"], x["outcome"]) - brier(x["model_p"], x["outcome"]), n=500)
        rows.append({
            "venue": venue, "markets": len(g), "days": g["resolution_date"].nunique(),
            "brier_market": round(bm, 4), "brier_model": round(bp, 4),
            "brier_blend_50_50": round(brier((g["mid"] + g["model_p"]) / 2, g["outcome"]), 4),
            "market_minus_model": round(bm - bp, 4),
            "diff_95ci": f"[{diff_ci[0]:.4f}, {diff_ci[1]:.4f}]",
            "slope_market": round(calibration_slope(g["mid"], g["outcome"])[1], 3),
            "slope_model": round(calibration_slope(g["model_p"], g["outcome"])[1], 3),
        })
    return pd.DataFrame(rows).set_index("venue")


def calibration_bins(ds: pd.DataFrame, horizon: int = 24,
                     edges=(0, .05, .15, .3, .5, .7, .85, .95, 1)) -> pd.DataFrame:
    """Realized frequency of YES by forecast bucket, for market and model."""
    d = with_quotes(ds)
    d = d[d["horizon_h"] == horizon]
    out = []
    for venue, g in d.groupby("venue"):
        for col, who in (("mid", "market"), ("model_p", "model")):
            b = pd.cut(g[col], edges, include_lowest=True)
            for iv, x in g.groupby(b, observed=True):
                n, k = len(x), x["outcome"].sum()
                lo, hi = _wilson(k, n)
                out.append({"venue": venue, "forecaster": who, "bucket": str(iv), "n": n,
                            "mean_forecast": x[col].mean(), "realized": k / n,
                            "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(out)


def _wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a proportion (ignores the same-day correlation,
    so it is too narrow; use it as a rough guide)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


# ================================================================ strategy

def fees(d: pd.DataFrame, price: pd.Series) -> pd.Series:
    """Taker fee per contract at `price`, by each row's venue (see compare.py)."""
    pm = d["venue"].eq("polymarket")
    out = pd.Series(0.0, index=d.index)
    if pm.any():
        rate = d.loc[pm, "fee_rate"].fillna(0.01)
        rate = rate.where(d.loc[pm, "fees_enabled"].fillna(True).astype(bool), 0.0)
        out[pm] = polymarket_fee(price[pm], rate)
    if (~pm).any():
        out[~pm] = kalshi_fee(price[~pm])
    return out


def simulate(ds: pd.DataFrame, venue: str, horizon: int, threshold: float, buffer: float,
             half_spread: float = POLY_HALF_SPREAD) -> pd.DataFrame:
    """Trades taken by the rule, one $1 contract each, held to resolution.

    Buy YES at the ask if  p_lo - ask - fee >= threshold,
    sell YES at the bid if bid - p_hi - fee >= threshold (the larger wins).
    Profit: buy = outcome - ask - fee;  sell = bid - outcome - fee.
    """
    d = with_quotes(ds[(ds["venue"] == venue) & (ds["horizon_h"] == horizon)], half_spread)
    d = d[d["mid"].between(*CONTESTED)].copy()
    if d.empty:
        return d
    lo, hi = d[f"p_lo_b{buffer:g}"], d[f"p_hi_b{buffer:g}"]
    d["fee_buy"] = fees(d, d["yes_ask"])
    d["fee_sell"] = fees(d, d["yes_bid"])
    e_buy = lo - d["yes_ask"] - d["fee_buy"]
    e_sell = d["yes_bid"] - hi - d["fee_sell"]
    d["side"] = np.where(e_buy >= e_sell, "buy_yes", "sell_yes")
    d["edge"] = np.maximum(e_buy, e_sell)
    t = d[d["edge"] >= threshold].copy()
    t["pnl"] = np.where(t["side"] == "buy_yes",
                        t["outcome"] - t["yes_ask"] - t["fee_buy"],
                        t["yes_bid"] - t["outcome"] - t["fee_sell"])
    t["capital"] = np.where(t["side"] == "buy_yes", t["yes_ask"], 1 - t["yes_bid"])
    return t


def metrics(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0, "days": 0}
    daily = t.groupby("resolution_date")["pnl"].sum()
    cum = daily.cumsum()
    sd = daily.std(ddof=1) if len(daily) > 1 else np.nan
    return {
        "trades": len(t), "days": len(daily),
        "win_rate": round(float((t["pnl"] > 0).mean()), 3),
        "mean_edge_c": round(100 * float(t["edge"].mean()), 2),
        "mean_pnl_c": round(100 * float(t["pnl"].mean()), 2),
        "total_pnl_usd": round(float(t["pnl"].sum()), 2),
        "return_on_capital": round(float(t["pnl"].sum() / t["capital"].sum()), 4),
        "daily_t_stat": round(float(daily.mean() / (sd / np.sqrt(len(daily)))), 2) if sd and sd > 0 else np.nan,
        "sharpe_annual": round(float(daily.mean() / sd * np.sqrt(365)), 2) if sd and sd > 0 else np.nan,
        "max_drawdown_usd": round(float((cum - cum.cummax()).min()), 2),
    }


def grid(ds: pd.DataFrame, sample: str) -> pd.DataFrame:
    d = ds[ds["sample"] == sample]
    rows = []
    for venue in sorted(d["venue"].unique()):
        for h in sorted(d["horizon_h"].unique(), reverse=True):
            for b in BUFFERS_USD:
                for th in THRESHOLDS:
                    m = metrics(simulate(d, venue, h, th, b))
                    rows.append({"venue": venue, "horizon_h": h, "buffer_usd": b,
                                 "threshold_c": 100 * th, **m})
    return pd.DataFrame(rows)


def choose(is_grid: pd.DataFrame) -> pd.DataFrame:
    """Pre-declared rule: per venue, the in-sample setting with the highest
    daily t-statistic among those with at least MIN_IS_TRADES trades on at
    least MIN_IS_DAYS days."""
    ok = is_grid[(is_grid["trades"] >= MIN_IS_TRADES) & (is_grid["days"] >= MIN_IS_DAYS)
                 & is_grid["horizon_h"].isin(PREDECLARED_HORIZONS_H)]
    ok = ok.dropna(subset=["daily_t_stat"])
    return ok.loc[ok.groupby("venue")["daily_t_stat"].idxmax()]


def pnl_ci(t: pd.DataFrame) -> str:
    if t.empty or t["resolution_date"].nunique() < 5:
        return "n/a"
    # Same as block_bootstrap(t, mean pnl), but fast: the mean of resampled
    # days is (sum of their profits) / (number of their trades), so we only
    # need each day's total and count, not a rebuilt table per resample.
    daily = t.groupby("resolution_date")["pnl"].agg(["sum", "count"])
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(daily), (1000, len(daily)))
    means = 100 * daily["sum"].to_numpy()[pick].sum(1) / daily["count"].to_numpy()[pick].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"[{lo:.2f}, {hi:.2f}]"


# ================================================================ report

def _md(df: pd.DataFrame) -> str:
    d = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                              (f"{v:g}" if isinstance(v, float) else str(v)) for v in r) + " |"
            for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


LONGSHOT_MIDS = (0.05, 0.20)


def naive_longshot(ds: pd.DataFrame, venue: str, horizon: int,
                   half_spread: float = POLY_HALF_SPREAD) -> pd.DataFrame:
    """Model-free benchmark: sell YES at the bid on every long shot (mid 5 to
    20 cents), no options model at all.

    Why: prediction markets are known to overprice long shots (the
    favorite-longshot bias). If this dumb rule earns as much as the model rule,
    the model is not adding anything; the profit just comes from the bias.
    """
    d = with_quotes(ds[(ds["venue"] == venue) & (ds["horizon_h"] == horizon)], half_spread)
    t = d[d["mid"].between(*LONGSHOT_MIDS)].copy()
    t["fee_sell"] = fees(t, t["yes_bid"])
    t["side"] = "sell_yes"
    t["pnl"] = t["yes_bid"] - t["outcome"] - t["fee_sell"]
    t["edge"] = t["yes_bid"] - t["model_p"] - t["fee_sell"]  # what the model would have said
    t["capital"] = 1 - t["yes_bid"]
    return t


def split_by_longshot(t: pd.DataFrame) -> pd.DataFrame:
    """Label each model-rule trade: would the blind long-shot rule also have
    made it (selling YES on a 5 to 20 cent mid)? Profit on the trades it would
    NOT have made is what the model adds beyond the long-shot bias."""
    t = t.copy()
    t["longshot_overlap"] = t["side"].eq("sell_yes") & t["mid"].between(*LONGSHOT_MIDS)
    return t


def simulate_maker(ds: pd.DataFrame, horizon: int, threshold: float, buffer: float,
                   window_h: float = MAKER_WINDOW_H) -> pd.DataFrame:
    """Kalshi limit-order (maker) version of the rule.

    Instead of paying the spread and the taker fee, POST an order at the
    current quote and wait `window_h` hours:
      sell YES: rest an offer at the ask, if  ask - p_hi >= threshold
      buy YES:  rest a bid at the bid,    if  p_lo - bid >= threshold
    Kalshi charges makers nothing on these markets (compare.py), so the whole
    gap is the edge if the order fills.

    When is it filled? Hourly candles do not show the queue, so we use a
    strict rule: only if some later trade printed THROUGH our price (above
    our offer, or below our bid). A trade exactly at our price might have
    filled someone ahead of us in the queue, so it does not count.

    The catch, adverse selection: a resting offer gets taken when buyers
    rush in, which is often right before BTC rises. So filled orders are not
    a random sample of posted ones. Comparing the profit of filled orders
    with the edge we expected when posting measures that cost.
    """
    d = with_quotes(ds[(ds["venue"] == "kalshi") & (ds["horizon_h"] == horizon)])
    d = d[d["mid"].between(*CONTESTED)].copy()
    if d.empty or "trade_high_after" not in d:
        return d.iloc[0:0]
    lo, hi = d[f"p_lo_b{buffer:g}"], d[f"p_hi_b{buffer:g}"]
    e_sell, e_buy = d["yes_ask"] - hi, lo - d["yes_bid"]
    d["side"] = np.where(e_buy >= e_sell, "buy_yes", "sell_yes")
    d["edge"] = np.maximum(e_buy, e_sell)
    t = d[d["edge"] >= threshold].copy()
    sell = t["side"].eq("sell_yes")
    t["limit"] = np.where(sell, t["yes_ask"], t["yes_bid"])
    tick = 0.01 - 1e-9
    t["filled"] = np.where(sell, t["trade_high_after"] >= t["limit"] + tick,
                           t["trade_low_after"] <= t["limit"] - tick)
    t["pnl"] = np.where(sell, t["limit"] - t["outcome"], t["outcome"] - t["limit"])
    t["capital"] = np.where(sell, 1 - t["limit"], t["limit"])
    return t


def maker_table(ds: pd.DataFrame, buffer: float = 25.0) -> pd.DataFrame:
    rows = []
    for sample in ("in_sample", "out_of_sample"):
        for h in sorted(ds["horizon_h"].unique(), reverse=True):
            for th in (0.01, 0.02, 0.03):
                t = simulate_maker(ds[ds["sample"] == sample], int(h), th, buffer)
                if t.empty:
                    continue
                f = t[t["filled"]]
                rows.append({"sample": sample, "horizon_h": int(h), "threshold_c": 100 * th,
                             "posted": len(t), "fill_rate": round(len(f) / len(t), 3),
                             "pnl_if_all_filled_c": round(100 * t["pnl"].mean(), 2),
                             **metrics(f), "mean_pnl_95ci_c": pnl_ci(f)})
    return pd.DataFrame(rows)


def report(ds: pd.DataFrame) -> str:
    from . import plots
    parts = ["# Backtest and calibration report", "",
             f"Dataset: {len(ds)} market observations, {ds['resolution_date'].nunique()} resolution days, "
             f"{ds['resolution_time'].min():%Y-%m-%d} to {ds['resolution_time'].max():%Y-%m-%d}. "
             f"Split: in-sample before {SPLIT_DATE:%Y-%m-%d}, out-of-sample from then on.", "",
             "Observations per venue, horizon and sample:", "",
             _md(ds.groupby(["venue", "horizon_h", "sample"]).agg(
                 obs=("outcome", "size"), days=("resolution_date", "nunique"),
                 priced=("price", lambda x: int(x.notna().sum())))),
             "", f"Usable (two-sided book no wider than {100 * MAX_SPREAD:g} cents): "
             f"{len(with_quotes(ds))} of {len(ds)} observations.",
             "", "## 1. Calibration (24 hours before resolution, all data)", "",
             "Lower Brier is better. Slope 1 is perfect; above 1 means prices are too timid "
             "(longshot bias), below 1 too bold. The 95% interval resamples whole days.", "",
             _md(calibration_summary(ds, 24)), "",
             "### Same, 6 hours before resolution", "", _md(calibration_summary(ds, 6)), "",
             "### Realized frequency by forecast bucket (24h)", "",
             _md(calibration_bins(ds, 24).round(3)), ""]

    is_grid, oos_grid = grid(ds, "in_sample"), grid(ds, "out_of_sample")
    chosen = choose(is_grid)
    parts += ["## 2. Strategy backtest", "",
              "Rule: trade one $1 contract when the conservative edge after spread and fees is at "
              "least the threshold; hold to resolution. Contested markets only (mid 5% to 95%). "
              f"Polymarket spread assumed: {100 * POLY_HALF_SPREAD:g} cent each side of the historical price.", "",
              "### Settings chosen in-sample (highest daily t-statistic, at least "
              f"{MIN_IS_TRADES} trades on {MIN_IS_DAYS} days)", "", _md(chosen.round(3)), ""]
    oos_rows = []
    for _, c in chosen.iterrows():
        for sample in ("in_sample", "out_of_sample"):
            t = simulate(ds[ds["sample"] == sample], c["venue"], int(c["horizon_h"]),
                         c["threshold_c"] / 100, c["buffer_usd"])
            oos_rows.append({"venue": c["venue"], "sample": sample, **metrics(t),
                             "mean_pnl_95ci_c": pnl_ci(t)})
    bench = []
    for _, c in chosen.iterrows():
        for sample in ("in_sample", "out_of_sample"):
            t = naive_longshot(ds[ds["sample"] == sample], c["venue"], int(c["horizon_h"]))
            bench.append({"venue": c["venue"], "horizon_h": int(c["horizon_h"]), "sample": sample,
                          **metrics(t), "mean_pnl_95ci_c": pnl_ci(t)})
    parts += ["### Chosen settings: in-sample vs out-of-sample (the honest result)", "",
              _md(pd.DataFrame(oos_rows)), "",
              "### Model-free benchmark: always sell YES on long shots (mid 5 to 20 cents)", "",
              "If this earns as much as the model rule, the profit comes from the "
              "favorite-longshot bias, not from the options model.", "",
              _md(pd.DataFrame(bench)), ""]
    split_rows, horizon_rows = [], []
    for _, c in chosen.iterrows():
        for h in sorted(ds["horizon_h"].unique(), reverse=True):
            for sample in ("in_sample", "out_of_sample"):
                t = simulate(ds[ds["sample"] == sample], c["venue"], int(h),
                             c["threshold_c"] / 100, c["buffer_usd"])
                horizon_rows.append({"venue": c["venue"], "horizon_h": int(h), "sample": sample,
                                     **metrics(t), "mean_pnl_95ci_c": pnl_ci(t)})
                if t.empty:
                    continue
                t = split_by_longshot(t)
                for overlap, g in t.groupby("longshot_overlap"):
                    split_rows.append({"venue": c["venue"], "horizon_h": int(h), "sample": sample,
                                       "trades_are": "long shots sold" if overlap else "everything else",
                                       **metrics(g), "mean_pnl_95ci_c": pnl_ci(g)})
    parts += ["### Does the model add anything beyond the long-shot bias?", "",
              "The model rule's trades (chosen threshold and buffer), split into the ones the blind "
              "long-shot rule would also have made and everything else (buying favorites, "
              "near-the-money strikes, selling YES above 20 cents). Profit on 'everything else' "
              "is skill the bias cannot explain.", "",
              _md(pd.DataFrame(split_rows)), "",
              "### By entry time (chosen threshold and buffer)", "",
              f"Only {', '.join(map(str, PREDECLARED_HORIZONS_H))} hours were declared before the "
              "first results; other horizons were added later to see whether the edge changes "
              "smoothly with time to resolution, and are never used to choose settings.", "",
              _md(pd.DataFrame(horizon_rows)), "",
              f"### Kalshi limit orders instead of taking the quote ($25 buffer, {MAKER_WINDOW_H:g}h wait)", "",
              "Post at the current quote, pay no fee and no spread, and count a fill only if a later "
              "trade printed through our price. pnl_if_all_filled_c is what posted orders would have "
              "earned had every one filled; the gap to mean_pnl_c (filled only) is the cost of "
              "adverse selection. See simulate_maker.", ""]
    mk = maker_table(ds)
    parts += [_md(mk) if not mk.empty else "No fill data in this dataset (rebuild it).", "",
              "### Polymarket sensitivity to the assumed spread (chosen settings, out-of-sample)", ""]
    sens = []
    for hs in (0.005, 0.01, 0.015):
        for _, c in chosen[chosen["venue"] == "polymarket"].iterrows():
            t = simulate(ds[ds["sample"] == "out_of_sample"], "polymarket", int(c["horizon_h"]),
                         c["threshold_c"] / 100, c["buffer_usd"], half_spread=hs)
            sens.append({"half_spread_c": 100 * hs, **metrics(t)})
    parts += [_md(pd.DataFrame(sens)) if sens else "n/a", "",
              "### Full grid, out-of-sample (every setting, so a lucky pick cannot hide)", "",
              _md(oos_grid), "", "### Full grid, in-sample", "", _md(is_grid), ""]
    text = "\n".join(parts) + "\n"
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "backtest.md").write_text(text, encoding="utf-8")
    plots.calibration_plot(calibration_bins(ds, 24), REPORTS / "figures" / "calibration.png")
    plots.backtest_pnl_plot(ds, chosen, simulate, SPLIT_DATE, REPORTS / "figures" / "backtest_pnl.png")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibration test and strategy backtest.")
    ap.add_argument("--no-build", action="store_true", help="reuse data/backtest_dataset.parquet")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("pm_options_arb.surface").setLevel(logging.ERROR)
    ds = pd.read_parquet(DATASET) if args.no_build else build_dataset(workers=args.workers)
    print(report(ds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
