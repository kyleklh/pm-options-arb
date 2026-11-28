"""Compare prediction market prices with option-implied probabilities.

For every snapshot we fit the Deribit surface, then for every open
"BTC above K at time T" market on Polymarket and Kalshi we compute the model
probability at exactly that strike and resolution time, and ask:

    Could you trade this market at its current bid or ask, pay the fee, and
    still come out ahead on average, if the options market's probability is
    the right one?

The two possible trades
-----------------------
A YES contract pays $1 if BTC ends above K. Let p be the model probability.

- Buy YES at the ask a. Expected payoff p, cost a + fee(a):
      edge_buy  = p - a - fee(a)
- Sell YES at the bid b. On both venues that is the same as buying NO at
  1 - b, which pays $1 with probability 1 - p:
      edge_sell = (1 - p) - (1 - b) - fee(1 - b) = b - p - fee(b)
  (both venues' fees depend on price only through p(1 - p), so
  fee(1 - b) = fee(b)).

`best_edge` is the larger of the two. A positive value means the gap
survives the spread and the fee.

Two more adjustments make the comparison fair:

- Settlement basis. Each strike is first converted into Deribit-index
  dollars: Polymarket settles on Binance BTC/USDT, which sits about $60 above
  USD prices because USDT trades slightly below $1. See fetch_spot.py.
- Model uncertainty. The model probability has its own error bar (option
  bid/ask spreads, residual basis). `best_edge_cons` uses the least
  favourable end of that band, so it only counts gaps that are bigger than
  what the model itself can resolve. This is the headline number. Using bid and ask (never the last trade
price) matters: the last trade can be hours old, and you cannot trade at the
mid.

Important: this is an expected value under the options market's risk-neutral
probability, not a riskless arbitrage. Locking it in would also need a hedge
on Deribit (with its own spread and fees), and the settlement sources differ
(see README). A positive edge says "the two markets disagree by more than the
prediction market's trading costs", which is the research question here.

Fees (per $1 contract, taker)
-----------------------------
- Polymarket: rate * p * (1 - p), with `rate` taken from each market's own
  fee schedule (0.01 for these crypto markets), makers pay nothing. Source:
  docs.polymarket.com, "Trading fees".
- Kalshi: 0.07 * M * C * p * (1 - p), rounded up. Source: Kalshi fee
  schedule PDF, "General Trading Fees", effective 2026-07-07. M is the taker
  multiplier; the API reports fee_multiplier 1 for KXBTCD, which is not in the
  PDF's list of non-standard series. The PDF rounds so that fee plus position
  cost is a whole centicent ($0.0001); the API docs say $0.000001 per fill.
  Either way it is below 0.01 cents per contract, so we skip rounding.
  Maker fees (resting orders that get filled later) would be
  0.0175 * M_maker * C * p * (1 - p), but the maker multiplier defaults to 0,
  so on these markets resting orders pay no fee. Our edges assume taking
  liquidity (crossing the spread), the cost of trading right now.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import storage
from .fetch_spot import basis_ratios
from .surface import fit_surface

log = logging.getLogger(__name__)

KALSHI_FEE_COEF = 0.07          # Kalshi fee schedule, effective 2026-07-07
MIN_MINUTES_TO_RESOLUTION = 10  # skip markets about to resolve
BASIS_SHIFT_USD = 50.0          # for the basis-sensitivity column
# Residual settlement uncertainty after converting strikes to Deribit-index
# dollars: exchange basis drift until resolution, the 60 second (Kalshi) or
# 1 minute candle (Polymarket) settlement windows, and the second or two
# between fetching the feeds. An assumption; the report shows 0 / 25 / 50.
BASIS_BUFFER_USD = 25.0
SENSITIVITY_BUFFERS_USD = (0.0, 50.0)  # also report the conservative edge at these
MIN_EDGE = 0.01  # a gap must be at least 1 cent per $1 contract to count as meaningful

MARKET_COLS = ["venue", "event_id", "market_id", "question", "strike", "resolution_time",
               "settlement_source", "yes_bid", "yes_ask", "yes_bid_size", "yes_ask_size",
               "last_price", "snapshot_time"]


# ---------------------------------------------------------------- loading

def load_feed(feed: str, bases: list[Path]) -> pd.DataFrame:
    """Load a feed from several snapshot folders (for example the local one
    and the cloud `data` branch clone), dropping duplicate snapshots."""
    frames = [storage.load_snapshots(feed, base=b) for b in bases]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    key = "instrument" if feed == "deribit" else "market_id"
    return df.drop_duplicates(["snapshot_time", key]).reset_index(drop=True)


def load_spot(bases: list[Path]) -> pd.DataFrame:
    frames = [storage.load_snapshots("spot", base=b) for b in bases]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(["snapshot_time", "source"])


# ---------------------------------------------------------------- fees

def polymarket_fee(price, rate, exponent=1.0):
    """Taker fee per share: rate * (p (1 - p))^exponent. With exponent 1 this
    is the documented rate * p * (1 - p)."""
    p = np.asarray(price, float)
    return np.asarray(rate, float) * (p * (1 - p)) ** np.asarray(exponent, float)


def kalshi_fee(price, multiplier=1.0, coef=KALSHI_FEE_COEF):
    """Taker fee per contract: coef * multiplier * p * (1 - p)."""
    p = np.asarray(price, float)
    return coef * np.asarray(multiplier, float) * p * (1 - p)


def market_fee(df: pd.DataFrame, price_col: str, kalshi_coef: float = KALSHI_FEE_COEF) -> pd.Series:
    """Fee per contract at the price in `price_col`, per each row's venue."""
    price = df[price_col]
    fee = pd.Series(np.nan, index=df.index)
    pm = df["venue"].eq("polymarket")
    if pm.any():
        rate = df.loc[pm, "fee_rate"].fillna(0.0)
        if "fees_enabled" in df:
            rate = rate.where(df.loc[pm, "fees_enabled"].fillna(True).astype(bool), 0.0)
        expo = df.loc[pm, "fee_exponent"].fillna(1.0) if "fee_exponent" in df else 1.0
        fee[pm] = polymarket_fee(price[pm], rate, expo)
    ks = df["venue"].eq("kalshi")
    if ks.any():
        mult = df.loc[ks, "fee_multiplier"].fillna(1.0) if "fee_multiplier" in df else 1.0
        fee[ks] = kalshi_fee(price[ks], mult, kalshi_coef)
    return fee


# ---------------------------------------------------------------- edges

def add_edges(df: pd.DataFrame, kalshi_coef: float = KALSHI_FEE_COEF) -> pd.DataFrame:
    """Add mid, spread, fees and the buy/sell edges (see module docstring)."""
    out = df.copy()
    out["mid"] = (out["yes_bid"] + out["yes_ask"]) / 2
    out["spread"] = out["yes_ask"] - out["yes_bid"]
    out["gap_mid"] = out["mid"] - out["model_p"]  # > 0: market thinks YES is likelier
    out["fee_buy"] = market_fee(out, "yes_ask", kalshi_coef)
    out["fee_sell"] = market_fee(out, "yes_bid", kalshi_coef)
    out["edge_buy_nofee"] = out["model_p"] - out["yes_ask"]
    out["edge_sell_nofee"] = out["yes_bid"] - out["model_p"]
    out["edge_buy"] = out["edge_buy_nofee"] - out["fee_buy"]
    out["edge_sell"] = out["edge_sell_nofee"] - out["fee_sell"]
    both = out[["edge_buy", "edge_sell"]]
    out["best_edge"] = both.max(axis=1)
    out["best_side"] = np.where(both.isna().all(axis=1), None,
                                np.where(out["edge_buy"].fillna(-np.inf) >= out["edge_sell"].fillna(-np.inf),
                                         "buy_yes", "sell_yes"))
    out["best_edge_nofee"] = out[["edge_buy_nofee", "edge_sell_nofee"]].max(axis=1)
    out["survives"] = out["best_edge"] > 0
    # Conservative: use the end of the model band least favourable to the trade.
    if "model_p_lo" in out:
        out["edge_buy_cons"] = out["model_p_lo"] - out["yes_ask"] - out["fee_buy"]
        out["edge_sell_cons"] = out["yes_bid"] - out["model_p_hi"] - out["fee_sell"]
        out["best_edge_cons"] = out[["edge_buy_cons", "edge_sell_cons"]].max(axis=1)
        out["survives_cons"] = out["best_edge_cons"] > 0
        for b in SENSITIVITY_BUFFERS_USD:
            lo, hi = out.get(f"model_p_lo_b{b:g}"), out.get(f"model_p_hi_b{b:g}")
            if lo is not None:
                out[f"best_edge_cons_b{b:g}"] = np.maximum(
                    lo - out["yes_ask"] - out["fee_buy"], out["yes_bid"] - hi - out["fee_sell"])
    # Contracts available at the quote we would trade against.
    out["size_at_best"] = np.where(out["best_side"] == "buy_yes", out["yes_ask_size"], out["yes_bid_size"])
    return out


# ---------------------------------------------------------------- matching

def _markets_for_snapshot(frames: list[pd.DataFrame], snap: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for f in frames:
        if f.empty:
            continue
        g = f[f["snapshot_time"] == snap]
        keep = [c for c in MARKET_COLS + ["fee_rate", "fee_exponent", "fees_enabled", "fee_multiplier"]
                if c in g.columns]
        rows.append(g[keep])
    if not rows:
        return pd.DataFrame()
    m = pd.concat(rows, ignore_index=True)
    soon = snap + pd.Timedelta(minutes=MIN_MINUTES_TO_RESOLUTION)
    m = m[m["strike"].notna() & (m["resolution_time"] > soon)
          & (m["yes_bid"].notna() | m["yes_ask"].notna())]
    return m


def compare_snapshot(deribit_snap: pd.DataFrame, markets: pd.DataFrame,
                     spot_snap: pd.DataFrame | None = None,
                     kalshi_coef: float = KALSHI_FEE_COEF,
                     basis_buffer_usd: float = BASIS_BUFFER_USD) -> pd.DataFrame:
    """Model probability and edges for every market in one snapshot."""
    surf = fit_surface(deribit_snap)
    ratios = basis_ratios(spot_snap)
    markets = markets.copy()
    markets["basis_ratio"] = markets["venue"].map(lambda v: ratios.get(v, (1.0, "assumed"))[0])
    markets["basis_source"] = markets["venue"].map(lambda v: ratios.get(v, (1.0, "assumed"))[1])
    # The strike expressed in Deribit-index dollars, the units of the model.
    markets["strike_model"] = markets["strike"] * markets["basis_ratio"]
    parts = []
    for t, g in markets.groupby("resolution_time"):
        K = g["strike_model"].to_numpy()
        p = surf.prob_above(K, t)
        band = surf.prob_band(K, t, strike_shift=basis_buffer_usd)
        up = surf.prob_above(K + BASIS_SHIFT_USD, t)["prob_above"].to_numpy()
        dn = surf.prob_above(K - BASIS_SHIFT_USD, t)["prob_above"].to_numpy()
        g = g.copy()
        g["model_p"] = p["prob_above"].to_numpy()
        g["model_p_flat"] = p["prob_above_flat"].to_numpy()
        g["model_p_lo"] = band["prob_lo"].to_numpy()
        g["model_p_hi"] = band["prob_hi"].to_numpy()
        g["model_vol_band"] = band["vol_shift"].to_numpy()
        for b in SENSITIVITY_BUFFERS_USD:
            bb = surf.prob_band(K, t, strike_shift=b)
            g[f"model_p_lo_b{b:g}"] = bb["prob_lo"].to_numpy()
            g[f"model_p_hi_b{b:g}"] = bb["prob_hi"].to_numpy()
        # What the model would say with no basis conversion (for comparison).
        g["model_p_raw_strike"] = surf.prob_above(g["strike"].to_numpy(), t)["prob_above"].to_numpy()
        g["model_iv"] = p["iv"].to_numpy()
        g["forward"] = p["forward"].to_numpy()
        g["log_moneyness"] = p["k"].to_numpy()
        g["interp"] = p["interp"].to_numpy()
        # How much the model probability moves if the strike (or equivalently
        # the settlement price) is off by $100: a yardstick for basis risk.
        g["prob_per_100usd"] = (dn - up) * (100.0 / (2 * BASIS_SHIFT_USD))
        parts.append(g)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["hours_to_resolution"] = (out["resolution_time"] - out["snapshot_time"]).dt.total_seconds() / 3600
    out["spot"] = surf.spot
    return add_edges(out, kalshi_coef)


CACHE_DIR = storage.ROOT / "data" / "comparison_cache"
CACHE_VERSION = 1  # bump when compare_snapshot's output changes, to invalidate old files


def _cache_path(snap: pd.Timestamp, kalshi_coef: float, buffer: float, cache_dir: Path) -> Path:
    tag = f"v{CACHE_VERSION}_k{kalshi_coef:g}_b{buffer:g}"
    return cache_dir / tag / f"{snap:%Y%m%dT%H%M%SZ}.parquet"


def build_comparison(bases: list[Path], kalshi_coef: float = KALSHI_FEE_COEF,
                     basis_buffer_usd: float = BASIS_BUFFER_USD,
                     cache_dir: Path | None = CACHE_DIR) -> pd.DataFrame:
    """Run compare_snapshot over every snapshot that has Deribit data plus at
    least one prediction market. Returns one tidy row per (snapshot, market).

    Each snapshot's result is cached (a snapshot never changes once taken),
    so after the first run only new snapshots are fitted. Weeks of 10 minute
    data would otherwise take hours to reprocess every time. Pass
    cache_dir=None to recompute everything."""
    deribit = load_feed("deribit", bases)
    pm_frames = [load_feed("polymarket", bases), load_feed("kalshi", bases)]
    spot = load_spot(bases)
    if deribit.empty:
        raise ValueError("No Deribit snapshots found")
    out = []
    for snap, d in deribit.groupby("snapshot_time"):
        path = _cache_path(snap, kalshi_coef, basis_buffer_usd, cache_dir) if cache_dir else None
        if path is not None and path.exists():
            out.append(pd.read_parquet(path))
            continue
        m = _markets_for_snapshot(pm_frames, snap)
        if m.empty:
            continue
        try:
            sp = spot[spot["snapshot_time"] == snap] if not spot.empty else None
            res = compare_snapshot(d, m, sp, kalshi_coef, basis_buffer_usd)
        except Exception as e:  # one bad snapshot should not stop the study
            log.warning("Skipping snapshot %s: %s", snap, e)
            continue
        if path is not None and not res.empty:
            path.parent.mkdir(parents=True, exist_ok=True)
            res.to_parquet(path, index=False)
        out.append(res)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True).sort_values(
        ["snapshot_time", "venue", "resolution_time", "strike"]).reset_index(drop=True)


HORIZONS = [0, 2, 12, 48, np.inf]
HORIZON_LABELS = ["< 2h", "2 to 12h", "12 to 48h", "> 48h"]


def contested(cmp: pd.DataFrame) -> pd.DataFrame:
    """Two-sided quotes on markets that are genuinely uncertain (mid between
    5% and 95%). Near-certain markets are excluded: there, the market cannot
    quote below its minimum tick (0.1 or 1 cent) while the model says about
    0, which looks like a tiny "edge" but would tie up almost $1 of capital
    to earn a fraction of a cent."""
    out = cmp[cmp["yes_bid"].notna() & cmp["yes_ask"].notna()
              & cmp["mid"].between(0.05, 0.95)].copy()
    out["horizon"] = pd.cut(out["hours_to_resolution"], HORIZONS, labels=HORIZON_LABELS)
    return out


def summary_table(cmp: pd.DataFrame, by=("venue", "horizon")) -> pd.DataFrame:
    """How big the gaps are and how often they survive costs.

    Columns (cents are per $1 contract):
    - mean_gap_c: average of market mid minus model. Negative means the
      market prices YES lower than the options do.
    - median_abs_gap_c: typical size of the disagreement, either direction.
    - pct_edge_after_fees: share with a positive edge after spread and fees,
      trusting the model probability exactly.
    - pct_cons_1c: share whose conservative edge (worst end of the model
      band, with a $25 basis buffer) is at least 1 cent. The headline.
    - pct_cons_1c_b0 / _b50: the same with a $0 or $50 basis buffer.
    - median_size: contracts available at the quote you would trade against.
    """
    c = contested(cmp)
    c["band_width"] = c["model_p_hi"] - c["model_p_lo"]
    g = c.groupby(list(by), observed=True)
    cols = {
        "obs": g.size(),
        "snapshots": g["snapshot_time"].nunique(),
        "median_spread_c": 100 * g["spread"].median(),
        "mean_gap_c": 100 * g["gap_mid"].mean(),
        "median_abs_gap_c": 100 * g["gap_mid"].apply(lambda x: x.abs().median()),
        "median_band_c": 100 * g["band_width"].median(),
        "pct_edge_after_fees": 100 * g["survives"].mean(),
        "pct_cons_1c": 100 * g["best_edge_cons"].apply(lambda x: (x >= MIN_EDGE).mean()),
    }
    for b in SENSITIVITY_BUFFERS_USD:
        col = f"best_edge_cons_b{b:g}"
        if col in c:
            cols[f"pct_cons_1c_b{b:g}"] = 100 * g[col].apply(lambda x: (x >= MIN_EDGE).mean())
    cols["median_size"] = g["size_at_best"].median()
    return pd.DataFrame(cols).round(2)


def moneyness_table(cmp: pd.DataFrame, min_hours: float = 12.0) -> pd.DataFrame:
    """Average gap by how far the strike is from the forward. A negative gap
    below the forward and a positive gap above it means the market prices
    both tails as more likely than the options do."""
    c = contested(cmp)
    c = c[c["hours_to_resolution"] >= min_hours].copy()
    c["strike_vs_forward"] = pd.cut(c["strike_model"] / c["forward"] - 1,
                                    [-1, -0.06, -0.03, -0.01, 0.01, 0.03, 0.06, 10],
                                    labels=["< -6%", "-6 to -3%", "-3 to -1%", "-1 to +1%",
                                            "+1 to +3%", "+3 to +6%", "> +6%"])
    g = c.groupby(["venue", "strike_vs_forward"], observed=True)
    return pd.DataFrame({"obs": g.size(), "mean_market_mid": g["mid"].mean(),
                         "mean_model_p": g["model_p"].mean(),
                         "mean_gap_c": 100 * g["gap_mid"].mean()}).round(3)


def median_shift_table(cmp: pd.DataFrame, min_hours: float = 12.0) -> pd.DataFrame:
    """For each event and snapshot, the strike where the market mid crosses
    50% minus the strike where the model crosses 50%: the gap between the
    market's and the options' median BTC price at resolution, in dollars."""
    c = contested(cmp)
    c = c[c["hours_to_resolution"] >= min_hours]
    rows = []
    for (snap, venue, event), g in c.groupby(["snapshot_time", "venue", "event_id"]):
        g = g.sort_values("strike_model")
        if len(g) < 4 or not (g["mid"].min() < 0.5 < g["mid"].max()):
            continue
        k_mkt = np.interp(0.5, g["mid"].to_numpy()[::-1], g["strike_model"].to_numpy()[::-1])
        k_mod = np.interp(0.5, g["model_p"].to_numpy()[::-1], g["strike_model"].to_numpy()[::-1])
        rows.append({"venue": venue, "event_id": event, "snapshot_time": snap,
                     "resolution_time": g["resolution_time"].iloc[0],
                     "median_shift_usd": k_mkt - k_mod})
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    return d.groupby(["venue", "resolution_time"]).agg(
        snapshots=("median_shift_usd", "size"), mean_shift_usd=("median_shift_usd", "mean"),
        min_shift_usd=("median_shift_usd", "min"), max_shift_usd=("median_shift_usd", "max")).round(0)
