# Comparison summary

Snapshots: 8, from 2026-11-28 04:17 to 2026-11-28 06:34 UTC. Market observations: 3219.

Settings: Kalshi taker fee coefficient 0.07 (Kalshi fee schedule, effective 2026-07-07), basis buffer $25, meaningful edge >= 1 cent. Contested markets only (mid between 5% and 95%). Cents are per $1 contract.

Basis conversion used: kalshi assumed: 2038, kalshi measured: 318, polymarket assumed: 746, polymarket measured: 117

## By venue and time to resolution

| venue | horizon | obs | snapshots | median_spread_c | mean_gap_c | median_abs_gap_c | median_band_c | pct_edge_after_fees | pct_cons_1c | pct_cons_1c_b0 | pct_cons_1c_b50 | median_size |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kalshi | < 2h | 32 | 7 | 1 | -1.54 | 8.65 | 8.49 | 90.62 | 59.38 | 87.5 | 37.5 | 1028.99 |
| kalshi | 12 to 48h | 82 | 8 | 1 | -1.13 | 1.06 | 2.82 | 37.8 | 1.22 | 13.41 | 0 | 3450.3 |
| kalshi | > 48h | 224 | 8 | 1 | -0.24 | 1.79 | 0.92 | 55.36 | 0 | 1.34 | 0 | 3318.86 |
| polymarket | < 2h | 39 | 8 | 77.9 | -3.12 | 29.11 | 5.24 | 28.21 | 17.95 | 20.51 | 17.95 | 16 |
| polymarket | 2 to 12h | 7 | 7 | 1 | -3.77 | 3.63 | 4.2 | 100 | 28.57 | 100 | 0 | 1400 |
| polymarket | 12 to 48h | 17 | 8 | 1 | -1.59 | 1.54 | 2.21 | 88.24 | 11.76 | 47.06 | 5.88 | 452 |
| polymarket | > 48h | 232 | 8 | 2 | -1.17 | 2.43 | 0.99 | 65.95 | 41.38 | 47.41 | 36.21 | 42.5 |

## Gap by strike relative to the forward (12+ hours to resolution)

| venue | strike_vs_forward | obs | mean_market_mid | mean_model_p | mean_gap_c |
|---|---|---|---|---|---|
| kalshi | < -6% | 56 | 0.896 | 0.903 | -0.697 |
| kalshi | -6 to -3% | 27 | 0.759 | 0.783 | -2.343 |
| kalshi | -3 to -1% | 45 | 0.772 | 0.787 | -1.494 |
| kalshi | -1 to +1% | 56 | 0.505 | 0.526 | -2.099 |
| kalshi | +1 to +3% | 40 | 0.258 | 0.259 | -0.112 |
| kalshi | +3 to +6% | 27 | 0.261 | 0.248 | 1.364 |
| kalshi | > +6% | 55 | 0.112 | 0.092 | 1.951 |
| polymarket | < -6% | 64 | 0.9 | 0.918 | -1.788 |
| polymarket | -6 to -3% | 18 | 0.765 | 0.802 | -3.721 |
| polymarket | -3 to -1% | 29 | 0.761 | 0.8 | -3.897 |
| polymarket | -1 to +1% | 49 | 0.473 | 0.501 | -2.836 |
| polymarket | +3 to +6% | 41 | 0.223 | 0.211 | 1.197 |
| polymarket | > +6% | 48 | 0.094 | 0.076 | 1.783 |

## Market median minus options median, in USD (12+ hours to resolution)

| venue | resolution_time | snapshots | mean_shift_usd | min_shift_usd | max_shift_usd |
|---|---|---|---|---|---|
| kalshi | 2026-11-28 22:00:00+00:00 | 8 | -54 | -81 | -20 |
| kalshi | 2026-12-04 22:00:00+00:00 | 8 | -166 | -201 | -129 |
| polymarket | 2026-11-30 17:00:00+00:00 | 3 | -139 | -165 | -102 |
| polymarket | 2026-12-01 17:00:00+00:00 | 8 | -208 | -252 | -148 |
| polymarket | 2026-12-02 17:00:00+00:00 | 8 | -222 | -281 | -176 |
| polymarket | 2026-12-03 17:00:00+00:00 | 8 | -303 | -343 | -263 |
| polymarket | 2026-12-04 17:00:00+00:00 | 8 | -284 | -337 | -237 |
