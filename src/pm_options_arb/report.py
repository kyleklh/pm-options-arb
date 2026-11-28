"""Run the full comparison and write the report.

    python -m pm_options_arb.report

Steps:
1. Load every snapshot from the snapshot folders (by default the cloud data
   branch clone in data/remote/snapshots plus local data/snapshots). Update the
   clone first with: git -C data/remote pull
2. For each snapshot: fit the Deribit surface, price every Polymarket and
   Kalshi market, compute gaps and edges (compare.py).
3. Settle every logged market that has resolved and score the live signals
   (settle.py).
4. Write:
   - data/comparison.parquet   one tidy row per (snapshot, market)
   - reports/summary.md        the tables below, in Markdown
   - reports/figures/*.png     the three plots (plots.py)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import compare, plots, settle, storage

ROOT = storage.ROOT


def _md_table(df: pd.DataFrame) -> str:
    """Plain Markdown table (avoids an extra dependency)."""
    d = df.reset_index()
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join("" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))
                              for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write_summary(cmp: pd.DataFrame, path: Path, kalshi_coef: float, buffer: float,
                  outcomes: pd.DataFrame | None = None) -> str:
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
    parts += ["", "## Live forward test (settled markets only)", "",
              "First signal per market (conservative edge >= 1 cent), scored against the real "
              "outcome at the real bid/ask seen then. See settle.py.", ""]
    if outcomes is not None and not outcomes.empty:
        scored = settle.score(settle.first_signals(cmp), outcomes)
        fs = settle.forward_summary(scored)
        parts.append(_md_table(fs) if not fs.empty else "No settled signals yet.")
        cand = settle.candidate_summary(cmp, outcomes)
        parts += ["", "Pre-registered candidate from the backtest (Kalshi 5pm ET markets, snapshot "
                  "closest to 6 hours before resolution, conservative edge >= 2 cents with the $50 "
                  "basis buffer), split into long shots sold and everything else:", "",
                  _md_table(cand) if not cand.empty else "No settled signals yet."]
        cal = settle.live_calibration(cmp, outcomes)
        parts += ["", "Live calibration 24 hours before resolution (lower Brier is better):", "",
                  _md_table(cal) if not cal.empty else "Not enough settled markets yet."]
    else:
        parts.append("No outcomes fetched yet.")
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
    outcomes = None
    try:  # settle any logged markets that have resolved (results are kept forever)
        markets = cmp.drop_duplicates(["venue", "market_id"])[["venue", "event_id", "market_id", "resolution_time"]]
        outcomes = settle.update_outcomes(markets)
    except Exception as e:
        logging.warning("Settling outcomes failed, report continues without them: %s", e)
    text = write_summary(cmp, args.out / "summary.md", args.kalshi_fee, args.basis_buffer, outcomes)
    figs = plots.make_all(cmp, args.out / "figures")
    print(text)
    print(f"Wrote {out_parquet}, {args.out / 'summary.md'} and {len(figs)} figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
