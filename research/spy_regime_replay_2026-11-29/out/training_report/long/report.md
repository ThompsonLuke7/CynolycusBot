# Training report: spy_long_walkforward

- Rows 41,724, 2022-01-03 14:30:00+00:00 .. 2026-04-01 20:00:00+00:00; out-of-sample splits: fold0, fold1, fold2, fold3, fold4, fold5, fold6, fold7, fold8
- Label kind: binary; signal = top 14% of scores

## Overall

- n: 41724
- base_rate: 0.0743
- auc: 0.7661
- precision_top5pct: 0.2109
- lift_top5pct: 2.8381
- precision_top10pct: 0.2023
- lift_top10pct: 2.7220
- precision_top15pct: 0.1904
- lift_top15pct: 2.5624
- precision_top20pct: 0.1824
- lift_top20pct: 2.4540

## By year

| year | n | base_rate | auc | precision_top5pct | lift_top5pct | precision_top10pct | lift_top10pct | precision_top15pct | lift_top15pct | precision_top20pct | lift_top20pct | auc_lo | auc_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2022 | 9899 | 0.0728 | 0.7658 | 0.1798 | 2.4685 | 0.1818 | 2.4963 | 0.1763 | 2.4201 | 0.1702 | 2.3368 | 0.7476 | 0.7832 |
| 2023 | 9814 | 0.0759 | 0.7591 | 0.2037 | 2.6829 | 0.2008 | 2.6454 | 0.1902 | 2.5049 | 0.1788 | 2.3555 | 0.7428 | 0.7727 |
| 2024 | 9811 | 0.0749 | 0.7619 | 0.2281 | 3.0448 | 0.2181 | 2.9119 | 0.1977 | 2.6386 | 0.186 | 2.4832 | 0.7467 | 0.7765 |
| 2025 | 9764 | 0.0741 | 0.784 | 0.2254 | 3.0399 | 0.2162 | 2.9156 | 0.2014 | 2.7158 | 0.193 | 2.6033 | 0.7703 | 0.7976 |
| 2026 | 2436 | 0.0722 | 0.7529 | 0.1885 | 2.6094 | 0.1762 | 2.4392 | 0.1736 | 2.4021 | 0.1725 | 2.3873 | 0.7186 | 0.7855 |

Charts: plots/metric_by_year.png, plots/calibration.png, plots/score_distribution.png, plots/price_window_*.png, plots/example_*.png

## Example windows (out of sample)

Random windows are an unselected sample; the others are chosen on outcome to show failure modes.

| kind | entity | session | signals | hits | true labels | chart |
|---|---|---|---|---|---|---|
| random | SPY | 2022-02-16 | 3 | 0 | 2 | plots/example_random_0.png |
| random | SPY | 2025-02-11 | 3 | 0 | 3 | plots/example_random_1.png |
| most_hits | SPY | 2023-08-03 | 9 | 5 | 6 | plots/example_most_hits_0.png |
| most_hits | SPY | 2023-01-30 | 15 | 4 | 4 | plots/example_most_hits_1.png |
| most_false_signals | SPY | 2023-02-21 | 26 | 1 | 2 | plots/example_most_false_signals_0.png |
| most_false_signals | SPY | 2026-03-27 | 24 | 1 | 2 | plots/example_most_false_signals_1.png |
| most_missed_labels | SPY | 2025-09-26 | 0 | 0 | 6 | plots/example_most_missed_labels_0.png |
| most_missed_labels | SPY | 2022-01-11 | 0 | 0 | 5 | plots/example_most_missed_labels_1.png |
