"""Tests for settling live markets and scoring signals (APIs are faked)."""

import json

import numpy as np
import pandas as pd
import pytest

from pm_options_arb import compare, settle

NOW = pd.Timestamp("2026-11-30 12:00", tz="UTC")


def fake_get_json(url, params=None, **kw):
    if "historical" in url:
        return {"markets": [], "cursor": ""}
    if "kalshi" in url:
        return {"cursor": "", "markets": [
            {"ticker": "K-1", "result": "yes", "expiration_value": "60100.5"},
            {"ticker": "K-2", "result": "no", "expiration_value": "60100.5"},
            {"ticker": "K-3", "result": "", "expiration_value": ""}]}       # not settled
    return {"markets": [
        {"id": "11", "closed": True, "outcomes": json.dumps(["Yes", "No"]), "outcomePrices": json.dumps(["0", "1"])},
        {"id": "12", "closed": True, "outcomes": json.dumps(["Yes", "No"]), "outcomePrices": json.dumps(["0.5", "0.5"])}]}


def test_update_outcomes_parses_and_skips(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(settle, "get_json", lambda url, params=None, **kw: calls.append(url) or fake_get_json(url, params))
    markets = pd.DataFrame({
        "venue": ["kalshi", "kalshi", "polymarket", "polymarket", "kalshi"],
        "event_id": ["KE", "KE", "77", "77", "LATER"],
        "market_id": ["K-1", "K-2", "11", "12", "K-9"],
        "resolution_time": [NOW - pd.Timedelta(days=1)] * 4 + [NOW + pd.Timedelta(hours=1)]})
    path = tmp_path / "outcomes.parquet"
    out = settle.update_outcomes(markets, now=NOW, path=path)
    got = {(r.venue, r.market_id): r.outcome for r in out.itertuples()}
    assert got == {("kalshi", "K-1"): 1, ("kalshi", "K-2"): 0, ("polymarket", "11"): 0}
    assert not any("LATER" in str(c) for c in calls)       # not resolved yet: not asked
    n_calls = len(calls)
    settle.update_outcomes(markets[markets["market_id"].isin(["K-1", "K-2", "11"])], now=NOW, path=path)
    assert len(calls) == n_calls                            # already known: not asked again


def signal_rows():
    base = {"venue": "kalshi", "event_id": "KE", "resolution_time": NOW, "yes_bid": 0.40, "yes_ask": 0.42,
            "model_p": 0.50, "model_p_lo": 0.48, "model_p_hi": 0.52, "fee_multiplier": 1.0,
            "yes_bid_size": 10.0, "yes_ask_size": 10.0, "hours_to_resolution": 20.0}
    rows = [{**base, "market_id": "K-1", "snapshot_time": NOW - pd.Timedelta(hours=h)} for h in (20, 19, 18)]
    rows.append({**base, "market_id": "K-2", "yes_bid": 0.49, "yes_ask": 0.51,
                 "snapshot_time": NOW - pd.Timedelta(hours=20)})  # no edge
    return compare.add_edges(pd.DataFrame(rows))


def test_first_signal_and_pnl():
    sig = settle.first_signals(signal_rows())
    assert list(sig["market_id"]) == ["K-1"]
    assert sig["snapshot_time"].iloc[0] == NOW - pd.Timedelta(hours=20)   # the earliest one
    outcomes = pd.DataFrame({"venue": ["kalshi"], "market_id": ["K-1"], "outcome": [1]})
    s = settle.score(sig, outcomes)
    fee = 0.07 * 0.42 * 0.58
    assert s["side"].iloc[0] == "buy_yes"
    assert s["pnl"].iloc[0] == pytest.approx(1 - 0.42 - fee)
    summary = settle.forward_summary(s)
    assert summary.loc["kalshi", "signals_settled"] == 1


def test_candidate_rule_uses_6h_snapshot_and_5pm_events():
    base = {"venue": "kalshi", "event_id": "KXBTCD-26DEC0117", "resolution_time": NOW,
            "yes_bid": 0.12, "yes_ask": 0.14, "model_p": 0.05, "model_p_lo": 0.04, "model_p_hi": 0.06,
            "model_p_lo_b50": 0.03, "model_p_hi_b50": 0.07, "fee_multiplier": 1.0,
            "yes_bid_size": 50.0, "yes_ask_size": 40.0}
    rows = [{**base, "market_id": "K-1", "hours_to_resolution": h,
             "snapshot_time": NOW - pd.Timedelta(hours=h)} for h in (8.0, 6.1, 3.0)]
    rows.append({**base, "market_id": "K-2", "event_id": "KXBTCD-26DEC0102",   # hourly event: ignored
                 "hours_to_resolution": 6.0, "snapshot_time": NOW - pd.Timedelta(hours=6)})
    rows.append({**base, "market_id": "K-3", "yes_bid": 0.07, "yes_ask": 0.09,  # edge too small
                 "hours_to_resolution": 6.0, "snapshot_time": NOW - pd.Timedelta(hours=6)})
    s = settle.candidate_signals(compare.add_edges(pd.DataFrame(rows)))
    assert list(s["market_id"]) == ["K-1"]
    r = s.iloc[0]
    assert r.hours_to_resolution == 6.1 and r.side == "sell_yes" and r.longshot_overlap
    assert r.best_edge_cons == pytest.approx(0.12 - 0.07 - 0.07 * 0.12 * 0.88)
    assert r.size_at_entry == 50.0
    out = settle.candidate_summary(compare.add_edges(pd.DataFrame(rows)),
                                   pd.DataFrame({"venue": ["kalshi"], "market_id": ["K-1"], "outcome": [0]}))
    assert out.loc["kalshi 6h: long shots sold", "signals_settled"] == 1


def test_comparison_cache_reuses_results(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fake_compare(d, m, sp, k, b):
        calls["n"] += 1
        return pd.DataFrame({"snapshot_time": [d["snapshot_time"].iloc[0]], "venue": ["kalshi"],
                             "resolution_time": [NOW], "strike": [1.0]})

    snaps = [NOW - pd.Timedelta(minutes=10 * i) for i in range(3)]
    monkeypatch.setattr(compare, "load_feed", lambda feed, bases: pd.DataFrame(
        {"snapshot_time": snaps, "market_id": ["x"] * 3, "instrument": ["i"] * 3}))
    monkeypatch.setattr(compare, "load_spot", lambda bases: pd.DataFrame())
    monkeypatch.setattr(compare, "_markets_for_snapshot", lambda frames, snap: pd.DataFrame({"a": [1]}))
    monkeypatch.setattr(compare, "compare_snapshot", fake_compare)
    first = compare.build_comparison([tmp_path], cache_dir=tmp_path / "cache")
    second = compare.build_comparison([tmp_path], cache_dir=tmp_path / "cache")
    assert calls["n"] == 3 and len(first) == len(second) == 3
