"""Plots for the comparison. Static PNGs (matplotlib), light theme.

Colors follow a validated palette: Polymarket is categorical slot 1 (blue),
Kalshi slot 2 (orange). Both pass the colorblind-separation checks as a pair.
The orange sits just under 3:1 contrast on white, so every chart names the
venues in text (panel titles or a legend), never by color alone.

Three figures:
1. model_vs_market.png: each market as its bid-ask range against the model
   probability, for the latest snapshot. On the diagonal, the two agree.
2. gap_over_time.png: the average gap (market mid minus model) over time,
   separately for strikes below and above the forward.
3. gap_vs_time_to_expiry.png: the gap and the conservative edge after
   fees, against hours left until resolution.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VENUE_COLOR = {"polymarket": "#257de0", "kalshi": "#f47230"}
VENUE_NAME = {"polymarket": "Polymarket", "kalshi": "Kalshi"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK_2,
        "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 150,
        "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def _break_gaps(s: pd.Series, max_gap: pd.Timedelta = pd.Timedelta(minutes=25)) -> pd.Series:
    """Insert a NaN wherever consecutive snapshots are far apart, so the line
    breaks instead of drawing values that were never observed."""
    if len(s) < 2:
        return s
    idx = s.index
    gaps = idx[1:][(idx[1:] - idx[:-1]) > max_gap]
    breaks = pd.Series(np.nan, index=gaps - pd.Timedelta(seconds=1))
    return pd.concat([s, breaks]).sort_index()


def _quoted(cmp: pd.DataFrame, min_hours: float = 2.0) -> pd.DataFrame:
    """Two-sided quotes on contested markets (mid between 5% and 95%), at
    least `min_hours` from resolution."""
    return cmp[cmp["yes_bid"].notna() & cmp["yes_ask"].notna()
               & cmp["mid"].between(0.05, 0.95)
               & (cmp["hours_to_resolution"] >= min_hours)]


def model_vs_market(cmp: pd.DataFrame, path: Path) -> Path:
    _style()
    snap = cmp["snapshot_time"].max()
    d = _quoted(cmp[cmp["snapshot_time"] == snap])
    venues = [v for v in ("polymarket", "kalshi") if v in set(d["venue"])]
    fig, axes = plt.subplots(1, len(venues), figsize=(5.2 * len(venues), 5.0), squeeze=False)
    for ax, v in zip(axes[0], venues):
        g = d[d["venue"] == v]
        c = VENUE_COLOR[v]
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1, zorder=1)
        ax.vlines(g["model_p"], g["yes_bid"], g["yes_ask"], color=c, lw=2, zorder=2)
        ax.scatter(g["model_p"], g["mid"], s=28, color=c, edgecolor="white", lw=1, zorder=3)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal",
               xlabel="Model probability (from Deribit options)",
               ylabel="Market price of YES (bid to ask)")
        ax.set_title(f"{VENUE_NAME[v]}: {len(g)} markets", loc="left")
        ax.text(0.03, 0.95, "market prices YES higher", color=INK_2, fontsize=9, va="top")
        ax.text(0.97, 0.05, "market prices YES lower", color=INK_2, fontsize=9, ha="right")
    fig.suptitle(f"BTC above K: prediction markets vs options-implied probability, "
                 f"{snap:%Y-%m-%d %H:%M} UTC", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, -0.02, "Each vertical bar is one market's bid-ask range; the dot is its mid. "
             "Contested markets only (mid 5% to 95%), resolving at least 2 hours later.",
             color=INK_2, fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path


def gap_over_time(cmp: pd.DataFrame, path: Path, min_hours: float = 12.0) -> Path:
    _style()
    d = _quoted(cmp, min_hours).copy()
    d["side"] = np.where(d["strike_model"] < d["forward"], "below", "above")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    titles = {"below": "Strikes below the forward", "above": "Strikes above the forward"}
    for ax, side in zip(axes, ("below", "above")):
        ax.axhline(0, color=AXIS, lw=1)
        for v in ("polymarket", "kalshi"):
            g = d[(d["venue"] == v) & (d["side"] == side)]
            if g.empty:
                continue
            s = 100 * g.groupby("snapshot_time")["gap_mid"].mean()
            line = _break_gaps(s)
            ax.plot(line.index, line.values, color=VENUE_COLOR[v], lw=2, marker="o", ms=6,
                    mec="white", mew=1, label=VENUE_NAME[v])
            ax.annotate(VENUE_NAME[v], (s.index[-1], s.values[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.set_title(titles[side], loc="left")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlabel(f"Snapshot time, UTC ({d['snapshot_time'].min():%Y-%m-%d} onward)")
    axes[0].set_ylabel("Average gap, market mid minus model (cents)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
    fig.suptitle("Gap over time (contested markets resolving 12+ hours later)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)
    return path


def gap_vs_time_to_expiry(cmp: pd.DataFrame, path: Path) -> Path:
    _style()
    d = _quoted(cmp, min_hours=0.0)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True)
    panels = [("gap_mid", "Gap: market mid minus model"),
              ("best_edge_cons", "Conservative edge after spread and fees")]
    for ax, (col, title) in zip(axes, panels):
        ax.axhline(0, color=AXIS, lw=1)
        for v in ("polymarket", "kalshi"):
            g = d[d["venue"] == v]
            ax.scatter(g["hours_to_resolution"], 100 * g[col], s=22, color=VENUE_COLOR[v],
                       edgecolor="white", lw=0.8, alpha=0.85, label=VENUE_NAME[v])
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
        ax.axvspan(d["hours_to_resolution"].min() * 0.8, 2, color="#f9f9f9", zorder=0)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Hours until the market resolves (log scale)")
        ax.set_ylabel("Cents per $1 contract")
    axes[1].text(0.98, 0.97, "above 0: gap survives costs", transform=axes[1].transAxes,
                 ha="right", va="top", color=INK_2, fontsize=9)
    fig.text(0.01, -0.03, "Shaded: under 2 hours to resolution, where the model is least reliable "
             "(before Deribit's first expiry, settlement basis dominates; see README).",
             color=INK_2, fontsize=9)
    axes[0].legend(loc="lower right")
    fig.suptitle("Gap vs time to resolution (contested markets, all snapshots)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(cmp: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [model_vs_market(cmp, out_dir / "model_vs_market.png"),
            gap_over_time(cmp, out_dir / "gap_over_time.png"),
            gap_vs_time_to_expiry(cmp, out_dir / "gap_vs_time_to_expiry.png")]


def calibration_plot(bins: pd.DataFrame, path: Path) -> Path:
    """Realized frequency of YES against the forecast, per venue, for the
    market price and the options model. On the diagonal = well calibrated."""
    _style()
    venues = [v for v in ("polymarket", "kalshi") if v in set(bins["venue"])]
    fig, axes = plt.subplots(1, len(venues), figsize=(5.2 * len(venues), 5.0), squeeze=False)
    styles = {"market": ("o", "-"), "model": ("s", "--")}
    for ax, v in zip(axes[0], venues):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
        for who in ("market", "model"):
            g = bins[(bins["venue"] == v) & (bins["forecaster"] == who)].sort_values("mean_forecast")
            mk, ls = styles[who]
            color = VENUE_COLOR[v] if who == "market" else INK_2
            ax.errorbar(g["mean_forecast"], g["realized"],
                        yerr=[g["realized"] - g["ci_lo"], g["ci_hi"] - g["realized"]],
                        color=color, marker=mk, ms=6, mec="white", lw=2, ls=ls, capsize=0,
                        elinewidth=1, label=f"{VENUE_NAME[v]} price" if who == "market" else "Options model")
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Forecast probability of YES",
               ylabel="How often YES actually happened")
        ax.set_title(f"{VENUE_NAME[v]}, 24 hours before resolution", loc="left")
        ax.legend(loc="upper left")
    fig.suptitle("Calibration: forecasts vs outcomes", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, -0.03, "Points on the diagonal are well calibrated. Bars are rough 95% intervals "
             "(too narrow: strikes on the same day are correlated).", color=INK_2, fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return path


def backtest_pnl_plot(ds: pd.DataFrame, chosen: pd.DataFrame, simulate, split, path: Path) -> Path:
    """Cumulative profit per $1 contract for the settings chosen in-sample,
    across the whole period, with the out-of-sample part shaded."""
    _style()
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.axhline(0, color=AXIS, lw=1)
    ax.axvspan(split, ds["resolution_time"].max(), color="#f9f9f9", zorder=0)
    ax.text(split, 1.0, "  out-of-sample", transform=ax.get_xaxis_transform(), va="top",
            color=INK_2, fontsize=9)
    for _, c in chosen.iterrows():
        t = simulate(ds, c["venue"], int(c["horizon_h"]), c["threshold_c"] / 100, c["buffer_usd"])
        if t.empty:
            continue
        daily = t.groupby("resolution_date")["pnl"].sum().cumsum()
        label = (f"{VENUE_NAME[c['venue']]} ({int(c['horizon_h'])}h, edge >= {c['threshold_c']:g}c, "
                 f"${c['buffer_usd']:g} buffer)")
        ax.plot(daily.index, daily.values, color=VENUE_COLOR[c["venue"]], lw=2, label=label)
        ax.annotate(VENUE_NAME[c["venue"]], (daily.index[-1], daily.values[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_ylabel(r"Cumulative profit in USD (one \$1 contract per trade)")
    ax.set_xlabel("Resolution date")
    ax.legend(loc="upper left")
    fig.suptitle("Strategy backtest with settings chosen in-sample", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)
    return path
