"""Read and write timestamped parquet snapshots.

Layout on disk (one small file per feed per run):

    data/snapshots/
        deribit/date=2026-11-27/deribit_20261127T231000Z.parquet
        polymarket/date=2026-11-27/polymarket_20261127T231000Z.parquet
        kalshi/date=2026-11-27/kalshi_20261127T231000Z.parquet
        runs.jsonl          one line per logger run: what worked, what failed

Why this shape:
- Parquet is a compressed, typed, columnar file format. It is far smaller and
  faster than CSV and keeps timestamps and numbers as real types.
- One file per run means a crash can never corrupt earlier data, and we never
  rewrite old files.
- The "date=YYYY-MM-DD" folder names are "hive partitions": pandas/pyarrow
  read them as a `date` column, and we can load just a few days when the data
  grows large.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_DIR = ROOT / "data" / "snapshots"


def stamp(ts: pd.Timestamp) -> str:
    """Compact UTC timestamp for filenames, e.g. 20261127T231000Z."""
    return ts.tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def write_snapshot(df: pd.DataFrame, feed: str, ts: pd.Timestamp,
                   base: Path = SNAPSHOT_DIR) -> Path:
    """Write one feed's snapshot. Writes to a temp file then renames it, so a
    run killed halfway never leaves a half-written parquet file behind."""
    out_dir = base / feed / f"date={ts.strftime('%Y-%m-%d')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{feed}_{stamp(ts)}.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


def append_run_record(record: dict, base: Path = SNAPSHOT_DIR) -> None:
    base.mkdir(parents=True, exist_ok=True)
    with open(base / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def load_snapshots(feed: str, base: Path = SNAPSHOT_DIR,
                   start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Load every snapshot for one feed into a single DataFrame.

    `start` / `end` are optional "YYYY-MM-DD" bounds on the date folder.
    Each row keeps its `snapshot_time`, so you can group by it to see how
    prices moved over time.
    """
    feed_dir = base / feed
    files = sorted(feed_dir.glob("date=*/*.parquet"))
    if start:
        files = [f for f in files if f.parent.name >= f"date={start}"]
    if end:
        files = [f for f in files if f.parent.name <= f"date={end}"]
    if not files:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def load_runs(base: Path = SNAPSHOT_DIR) -> pd.DataFrame:
    path = base / "runs.jsonl"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_json(path, lines=True)
