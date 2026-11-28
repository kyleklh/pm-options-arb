"""Snapshot logger: fetch all three feeds once, save them, and exit.

Run it with:

    python -m pm_options_arb.logger

It is meant to be started by a scheduler every 10 minutes (Windows Task
Scheduler, cron, or GitHub Actions). Design rules:

- Run once and exit. The scheduler handles the repetition.
- Never crash because one feed failed. Each feed is fetched inside its own
  try/except; if Kalshi is down, Deribit and Polymarket are still saved.
- Leave a trail. Every run appends a line to data/snapshots/runs.jsonl
  (which feeds worked, row counts, timings, error messages) and writes
  human-readable logs to logs/logger.log.
- All feeds in one run share the same `snapshot_time`, so they can be lined
  up exactly later. Each feed takes about a second, so they are close enough
  to treat as simultaneous for 10 minute sampling.

Exit code: 0 if at least one feed was saved, 1 if every feed failed (so a
scheduler that emails on failure only bothers you when nothing worked).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable

import pandas as pd

from . import fetch_deribit, fetch_kalshi, fetch_polymarket, fetch_spot, storage

log = logging.getLogger("pm_options_arb.logger")
LOG_DIR = storage.ROOT / "logs"


def _deribit() -> pd.DataFrame:
    df = fetch_deribit.fetch_options()
    # Spot index at the same moment, handy for checking the forward curve.
    try:
        df["spot_index"] = fetch_deribit.fetch_index_price()
    except Exception as e:  # nice to have, not worth failing the feed over
        log.warning("Deribit index price failed: %s", e)
        df["spot_index"] = float("nan")
    return df


FEEDS: dict[str, Callable[[], pd.DataFrame]] = {
    "deribit": _deribit,
    "polymarket": fetch_polymarket.fetch_markets,
    "kalshi": fetch_kalshi.fetch_markets,
    # Spot prices from several sources, to measure settlement basis
    # (USDT vs USD, Binance vs index). See fetch_spot.py.
    "spot": fetch_spot.fetch_spot,
}


def setup_logging(log_dir: Path = LOG_DIR) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Rotate at 5 MB, keep 5 old files, so the log never grows without bound.
    fh = RotatingFileHandler(log_dir / "logger.log", maxBytes=5_000_000,
                             backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [fh, sh]


def run_once(feeds: dict[str, Callable[[], pd.DataFrame]] = FEEDS,
             base: Path = storage.SNAPSHOT_DIR) -> dict:
    """Fetch and save every feed. Returns the run record (also saved)."""
    ts = pd.Timestamp.now(tz="UTC").floor("s")
    record = {"snapshot_time": ts.isoformat(), "feeds": {}}
    for name, fetch in feeds.items():
        t0 = time.perf_counter()
        try:
            df = fetch()
            df["snapshot_time"] = ts
            path = storage.write_snapshot(df, name, ts, base)
            record["feeds"][name] = {"ok": True, "rows": len(df),
                                     "seconds": round(time.perf_counter() - t0, 2),
                                     "file": path.relative_to(base).as_posix()}
            log.info("%s: saved %d rows to %s", name, len(df), path.name)
        except Exception as e:
            record["feeds"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}",
                                     "seconds": round(time.perf_counter() - t0, 2)}
            log.error("%s: FAILED %s\n%s", name, e, traceback.format_exc())
    record["ok_count"] = sum(f["ok"] for f in record["feeds"].values())
    try:
        storage.append_run_record(record, base)
    except Exception as e:
        log.error("Could not write run record: %s", e)
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Save one snapshot of all feeds.")
    ap.add_argument("--feeds", nargs="+", choices=list(FEEDS), default=list(FEEDS))
    ap.add_argument("--out-dir", type=Path, default=storage.SNAPSHOT_DIR)
    args = ap.parse_args(argv)
    setup_logging()
    try:
        record = run_once({k: FEEDS[k] for k in args.feeds}, args.out_dir)
    except Exception:
        # Last line of defense: something outside the per-feed blocks broke.
        log.critical("Logger crashed:\n%s", traceback.format_exc())
        return 1
    log.info("Run done: %d/%d feeds saved", record["ok_count"], len(args.feeds))
    return 0 if record["ok_count"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
