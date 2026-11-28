"""Forward test: settle the live-logged markets and score the live signals.

    python -m pm_options_arb.settle

The backtest rebuilds the past from trades and assumed spreads. This is the
cleaner test: the logger recorded the real bid and ask and the model every
10 minutes, so once a market resolves we can check exactly what would have
happened to every signal the live system flagged. Nothing is reconstructed.

Steps:
1. Find every logged market whose resolution time has passed (with a margin,
   so the venue has time to publish the result).
2. Ask the venue for the outcome. Kalshi publishes `result` and the official
   settlement price; Polymarket publishes the final outcome prices. Outcomes
   are stored in data/outcomes.parquet and never asked for again.
3. Score signals: for each market, the FIRST snapshot where the conservative
   edge was at least 1 cent (that is when a trader following the rule would
   have acted). Profit per $1 contract: buy YES = outcome - ask - fee,
   sell YES = bid - outcome - fee.
4. Calibration on live data: for each market, the snapshot closest to 24 hours
   before resolution, comparing market mid and model with the outcome.

Outcomes do not need the computer to be on at resolution: the venues keep
them permanently, so this can be run any time later.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import compare, storage
from .history import GAMMA, KALSHI
from .http import FetchError, get_json

log = logging.getLogger(__name__)

OUTCOMES = storage.ROOT / "data" / "outcomes.parquet"
SETTLE_MARGIN = pd.Timedelta(hours=2)


# ---------------------------------------------------------------- outcomes

def _kalshi_event_outcomes(event_ticker: str) -> list[dict]:
    """Results for every market in a settled Kalshi event (live API first,
    then the historical one for older events)."""
    for base in (f"{KALSHI}/markets", f"{KALSHI}/historical/markets"):
        markets, cursor = [], None
        while True:
            params = {"event_ticker": event_ticker, "limit": 1000}
            if cursor:
                params["cursor"] = cursor
            page = get_json(base, params)
            markets += page.get("markets", [])
            cursor = page.get("cursor")
            if not cursor or not page.get("markets"):
                break
        if markets:
            return [{"venue": "kalshi", "market_id": m["ticker"], "outcome": int(m["result"] == "yes"),
                     "settlement_value": pd.to_numeric(m.get("expiration_value"), errors="coerce")}
                    for m in markets if m.get("result") in ("yes", "no")]
    return []


def _polymarket_event_outcomes(event_id: str) -> list[dict]:
    ev = get_json(f"{GAMMA}/events/{event_id}")
    out = []
    for m in ev.get("markets") or []:
        try:
            outcomes = json.loads(m.get("outcomes") or "[]")
            prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        except (ValueError, TypeError):
            continue
        if not m.get("closed") or sorted(prices) != [0.0, 1.0]:
            continue  # not resolved yet, or split 50/50 by a fallback rule
        yes = [o.lower() for o in outcomes].index("yes") if "Yes" in outcomes else 0
        out.append({"venue": "polymarket", "market_id": str(m["id"]),
                    "outcome": int(prices[yes] == 1.0), "settlement_value": np.nan})
    return out


def update_outcomes(markets: pd.DataFrame, now: pd.Timestamp | None = None,
                    path: Path = OUTCOMES) -> pd.DataFrame:
    """Fetch outcomes for logged markets that resolved, skipping known ones."""
    now = now or pd.Timestamp.now(tz="UTC")
    known = pd.read_parquet(path) if path.exists() else pd.DataFrame(
        columns=["venue", "market_id", "outcome", "settlement_value"])
    done = set(zip(known["venue"], known["market_id"].astype(str)))
    due = markets[markets["resolution_time"] < now - SETTLE_MARGIN].copy()
    due["market_id"] = due["market_id"].astype(str)
    due = due[[(v, m) not in done for v, m in zip(due["venue"], due["market_id"])]]
    new = []
    for (venue, event), _ in due.groupby(["venue", "event_id"]):
        try:
            rows = (_kalshi_event_outcomes(event) if venue == "kalshi"
                    else _polymarket_event_outcomes(event))
        except FetchError as e:
            log.warning("Could not settle %s %s yet: %s", venue, event, e)
            continue
        new += rows
    if new:
        add = pd.DataFrame(new)
        add["market_id"] = add["market_id"].astype(str)
        known = (pd.concat([known, add], ignore_index=True)
                 .drop_duplicates(["venue", "market_id"], keep="last"))
        path.parent.mkdir(parents=True, exist_ok=True)
        known.to_parquet(path, index=False)
    return known


# ---------------------------------------------------------------- scoring

def first_signals(cmp: pd.DataFrame, min_edge: float = compare.MIN_EDGE) -> pd.DataFrame:
    """The first snapshot per market where the conservative edge reached
    `min_edge` on a contested market: when a rule follower would have traded."""
    c = compare.contested(cmp)
    s = c[c["best_edge_cons"] >= min_edge].sort_values("snapshot_time")
    s = s.drop_duplicates(["venue", "market_id"], keep="first").copy()
    s["side"] = np.where(s["edge_buy_cons"] >= s["edge_sell_cons"], "buy_yes", "sell_yes")
    return s


def score(signals: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    s = signals.copy()
    s["market_id"] = s["market_id"].astype(str)
    s = s.merge(outcomes[["venue", "market_id", "outcome"]], on=["venue", "market_id"], how="inner")
    s["pnl"] = np.where(s["side"] == "buy_yes",
                        s["outcome"] - s["yes_ask"] - s["fee_buy"],
                        s["yes_bid"] - s["outcome"] - s["fee_sell"])
    s["resolution_date"] = s["resolution_time"].dt.floor("D")
    return s


def forward_summary(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return pd.DataFrame()
    g = scored.groupby("venue")
    return pd.DataFrame({
        "signals_settled": g.size(),
        "days": g["resolution_date"].nunique(),
        "win_rate": g["pnl"].apply(lambda x: (x > 0).mean()).round(3),
        "mean_edge_at_entry_c": (100 * g["best_edge_cons"].mean()).round(2),
        "mean_pnl_c": (100 * g["pnl"].mean()).round(2),
        "total_pnl_usd": g["pnl"].sum().round(2),
    })


# The one rule the historical backtest left standing (backtest.py, chosen
# in-sample, held up out-of-sample). Declared here BEFORE any live result, so
# the forward test is a clean test of it: no tuning after the fact.
CANDIDATE = {"venue": "kalshi", "event_suffix": "17",   # daily 5pm ET events, as in the backtest
             "hours": 6.0, "tolerance_h": 0.25, "buffer_usd": 50, "threshold": 0.02}
LONGSHOT_MIDS = (0.05, 0.20)


def candidate_signals(cmp: pd.DataFrame, rule: dict = CANDIDATE) -> pd.DataFrame:
    """Signals of the pre-registered candidate rule in the live data: for each
    market, the snapshot closest to `hours` before resolution; trade if the
    conservative edge with the `buffer_usd` model band is at least `threshold`."""
    c = compare.contested(cmp)
    lo_col, hi_col = f"model_p_lo_b{rule['buffer_usd']:g}", f"model_p_hi_b{rule['buffer_usd']:g}"
    if lo_col not in c:
        return c.iloc[0:0]
    c = c[(c["venue"] == rule["venue"])
          & c["event_id"].astype(str).str.endswith(rule["event_suffix"])
          & ((c["hours_to_resolution"] - rule["hours"]).abs() <= rule["tolerance_h"])].copy()
    c["dist"] = (c["hours_to_resolution"] - rule["hours"]).abs()
    c = c.sort_values("dist").drop_duplicates(["venue", "market_id"])
    e_buy = c[lo_col] - c["yes_ask"] - c["fee_buy"]
    e_sell = c["yes_bid"] - c[hi_col] - c["fee_sell"]
    c["side"] = np.where(e_buy >= e_sell, "buy_yes", "sell_yes")
    c["best_edge_cons"] = np.maximum(e_buy, e_sell)   # what forward_summary reports
    s = c[c["best_edge_cons"] >= rule["threshold"]].copy()
    s["longshot_overlap"] = s["side"].eq("sell_yes") & s["mid"].between(*LONGSHOT_MIDS)
    s["size_at_entry"] = np.where(s["side"] == "buy_yes", s["yes_ask_size"], s["yes_bid_size"])
    return s


def candidate_summary(cmp: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    s = candidate_signals(cmp)
    if s.empty or outcomes is None or outcomes.empty:
        return pd.DataFrame()
    scored = score(s, outcomes)
    if scored.empty:
        return pd.DataFrame()
    scored["venue"] = np.where(scored["longshot_overlap"], "kalshi 6h: long shots sold",
                               "kalshi 6h: everything else")
    out = forward_summary(scored)
    out["median_size_contracts"] = scored.groupby("venue")["size_at_entry"].median()
    return out


def live_calibration(cmp: pd.DataFrame, outcomes: pd.DataFrame, hours: float = 24.0,
                     tolerance_h: float = 1.0) -> pd.DataFrame:
    """Brier scores of market mid and model, `hours` before resolution."""
    c = compare.contested(cmp)
    c = c[(c["hours_to_resolution"] - hours).abs() <= tolerance_h].copy()
    c["dist"] = (c["hours_to_resolution"] - hours).abs()
    c = c.sort_values("dist").drop_duplicates(["venue", "market_id"])
    c["market_id"] = c["market_id"].astype(str)
    c = c.merge(outcomes[["venue", "market_id", "outcome"]], on=["venue", "market_id"])
    if c.empty:
        return pd.DataFrame()
    g = c.groupby("venue")
    return pd.DataFrame({
        "markets": g.size(), "days": g["resolution_time"].apply(lambda x: x.dt.floor("D").nunique()),
        "brier_market": g.apply(lambda x: np.mean((x["mid"] - x["outcome"]) ** 2)).round(4),
        "brier_model": g.apply(lambda x: np.mean((x["model_p"] - x["outcome"]) ** 2)).round(4),
    })


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Settle live markets and score live signals.")
    ap.add_argument("--bases", nargs="+", type=Path,
                    default=[storage.ROOT / "data" / "remote" / "snapshots", storage.ROOT / "data" / "snapshots"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    cmp = compare.build_comparison([b for b in args.bases if b.exists()])
    markets = cmp.drop_duplicates(["venue", "market_id"])[["venue", "event_id", "market_id", "resolution_time"]]
    outcomes = update_outcomes(markets)
    scored = score(first_signals(cmp), outcomes)
    print(f"Markets logged: {len(markets)}, settled so far: {len(outcomes)}")
    print("\nForward test (first signal per market, conservative edge >= 1 cent):")
    print(forward_summary(scored).to_string() if not scored.empty else "  no settled signals yet")
    cand = candidate_summary(cmp, outcomes)
    print("\nPre-registered candidate (Kalshi 5pm, 6h before, edge >= 2c, $50 buffer):")
    print(cand.to_string() if not cand.empty else "  no settled signals yet")
    cal = live_calibration(cmp, outcomes)
    print("\nLive calibration, 24 hours before resolution:")
    print(cal.to_string() if not cal.empty else "  not enough settled markets yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
