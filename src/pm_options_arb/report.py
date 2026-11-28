"""Run the full comparison and write the report.

    python -m pm_options_arb.report

Steps:
1. Load every snapshot from the snapshot folders (by default the cloud data
   branch clone in data/remote/snapshots plus local data/snapshots). Update the
   clone first with: git -C data/remote pull
2. For each snapshot: fit the Deribit surface, price every Polymarket and
   Kalshi market, compute gaps and edges (compare.py).
3. Write:
   - data/comparison.parquet   one tidy row per (snapshot, market)
   - reports/summary.md        the tables below, in Markdown
   - reports/figures/*.png     the three plots (plots.py)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import compare, plots, storage

ROOT = storage.ROOT


def _md_table(df: pd.DataFrame) -> str:
    """Plain Markdown table (avoids an extra dependency)."""
    d = df.reset_index()
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join("" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))
                              for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_summary(cmp: pd.DataFrame, path: Path, kalshi_coef: float, buffer: float) -> str:
    snaps = cmp["snapshot_time"]
    parts = [
        "# Comparison summary",
        "",
        f"Snapshots: {snaps.nunique()}, from {snaps.min():%Y-%m-%d %H:%M} to "
        f"{snaps.max():%Y-%m-%d %H:%M} UTC. Market observations: {len(cmp)}.",
        "",
        f"Settings: Kalshi taker fee coefficient {kalshi_coef} (Kalshi fee schedule, effective 2026-07-07), "
        f"basis buffer ${buffer:g}, meaningful edge >= {100 * compare.MIN_EDGE:g} cent. "
        "Contested markets only (mid between 5% and 95%). Cents are per $1 contract.",
        "",
        "Basis conversion used: " + ", ".join(
            f"{v} {s}: {n}" for (v, s), n in cmp.groupby(["venue", "basis_source"]).size().items()),
        "",
        "## By venue and time to resolution",
        "",
        _md_table(compare.summary_table(cmp)),
        "",
        "## Gap by strike relative to the forward (12+ hours to resolution)",
        "",
        _md_table(compare.moneyness_table(cmp)),
        "",
        "## Market median minus options median, in USD (12+ hours to resolution)",
        "",
    ]
    ms = compare.median_shift_table(cmp)
    parts.append(_md_table(ms) if not ms.empty else "Not enough contested strikes.")
    text = "\n".join(parts) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare prediction markets with Deribit options.")
    ap.add_argument("--bases", nargs="+", type=Path,
                    default=[ROOT / "data" / "remote" / "snapshots", ROOT / "data" / "snapshots"])
    ap.add_argument("--kalshi-fee", type=float, default=compare.KALSHI_FEE_COEF)
    ap.add_argument("--basis-buffer", type=float, default=compare.BASIS_BUFFER_USD)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    bases = [b for b in args.bases if b.exists()]
    cmp = compare.build_comparison(bases, args.kalshi_fee, args.basis_buffer)
    if cmp.empty:
        print("No comparable snapshots found.")
        return 1
    out_parquet = ROOT / "data" / "comparison.parquet"
    cmp.to_parquet(out_parquet, index=False)
    text = write_summary(cmp, args.out / "summary.md", args.kalshi_fee, args.basis_buffer)
    figs = plots.make_all(cmp, args.out / "figures")
    print(text)
    print(f"Wrote {out_parquet}, {args.out / 'summary.md'} and {len(figs)} figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
