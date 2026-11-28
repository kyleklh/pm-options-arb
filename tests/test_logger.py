"""Logger tests: one feed failing must not stop the others (no network)."""

import pandas as pd

from pm_options_arb import logger, storage


def good():
    return pd.DataFrame({"strike": [60000.0, 61000.0], "yes_bid": [0.5, 0.4]})


def bad():
    raise RuntimeError("venue down")


def test_one_failure_does_not_stop_others(tmp_path):
    rec = logger.run_once({"a": good, "b": bad, "c": good}, base=tmp_path)
    assert rec["ok_count"] == 2
    assert rec["feeds"]["b"]["ok"] is False and "venue down" in rec["feeds"]["b"]["error"]

    df = storage.load_snapshots("a", base=tmp_path)
    assert len(df) == 2 and "snapshot_time" in df.columns
    assert storage.load_snapshots("b", base=tmp_path).empty

    runs = storage.load_runs(base=tmp_path)
    assert len(runs) == 1


def test_snapshots_accumulate(tmp_path):
    ts1 = pd.Timestamp("2026-11-27 23:00", tz="UTC")
    ts2 = pd.Timestamp("2026-11-28 00:10", tz="UTC")
    for ts in (ts1, ts2):
        df = good()
        df["snapshot_time"] = ts
        storage.write_snapshot(df, "a", ts, base=tmp_path)
    df = storage.load_snapshots("a", base=tmp_path)
    assert df.snapshot_time.nunique() == 2
    # Date filter keeps only the second snapshot (2 rows).
    later = storage.load_snapshots("a", base=tmp_path, start="2026-11-28")
    assert later.snapshot_time.nunique() == 1 and len(later) == 2


def test_main_exit_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(logger, "setup_logging", lambda: None)
    monkeypatch.setattr(logger, "FEEDS", {"a": bad})
    assert logger.main(["--feeds", "a", "--out-dir", str(tmp_path)]) == 1
    monkeypatch.setattr(logger, "FEEDS", {"a": good})
    assert logger.main(["--feeds", "a", "--out-dir", str(tmp_path)]) == 0
