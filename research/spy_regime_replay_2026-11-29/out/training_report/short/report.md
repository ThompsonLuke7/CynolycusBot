# Training report: spy_short_walkforward

- Rows 41,724, 2022-01-03 14:30:00+00:00 .. 2026-04-01 20:00:00+00:00; out-of-sample splits: fold0, fold1, fold2, fold3, fold4, fold5, fold6, fold7, fold8
- Label kind: binary; signal = top 9% of scores

## Overall

- n: 41724
- base_rate: 0.0725
- auc: 0.7441
- precision_top5pct: 0.1788
- lift_top5pct: 2.4680
- precision_top9pct: 0.1762
- lift_top9pct: 2.4317
- precision_top10pct: 0.1738
- lift_top10pct: 2.3985
- precision_top20pct: 0.1548
- lift_top20pct: 2.1369

## By year

| year | n | base_rate | auc | precision_top5pct | lift_top5pct | precision_top9pct | lift_top9pct | precision_top10pct | lift_top10pct | precision_top20pct | lift_top20pct | auc_lo | auc_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2022 | 9899 | 0.0707 | 0.7535 | 0.1515 | 2.1426 | 0.1504 | 2.1265 | 0.1525 | 2.1569 | 0.1596 | 2.2569 | 0.7364 | 0.7684 |
| 2023 | 9814 | 0.0736 | 0.7536 | 0.1955 | 2.6577 | 0.195 | 2.6508 | 0.1906 | 2.5911 | 0.1691 | 2.2989 | 0.7378 | 0.7725 |
| 2024 | 9811 | 0.0719 | 0.7538 | 0.2118 | 2.9477 | 0.1855 | 2.581 | 0.1886 | 2.6244 | 0.1544 | 2.1492 | 0.7378 | 0.7696 |
| 2025 | 9764 | 0.0728 | 0.7347 | 0.1578 | 2.1669 | 0.1645 | 2.2589 | 0.1629 | 2.2372 | 0.1485 | 2.0392 | 0.7176 | 0.7516 |
| 2026 | 2436 | 0.0759 | 0.7745 | 0.1803 | 2.3745 | 0.2052 | 2.7025 | 0.2008 | 2.6443 | 0.1828 | 2.4064 | 0.7406 | 0.8094 |

Charts: plots/metric_by_year.png, plots/calibration.png, plots/score_distribution.png, plots/price_window_*.png, plots/example_*.png

## Example windows (out of sample)

Random windows are an unselected sample; the others are chosen on outcome to show failure modes.

| kind | entity | session | signals | hits | true labels | chart |
|---|---|---|---|---|---|---|
| random | SPY | 2022-02-16 | 0 | 0 | 3 | plots/example_random_0.png |
| random | SPY | 2025-02-11 | 2 | 2 | 3 | plots/example_random_1.png |
| most_hits | SPY | 2024-01-10 | 12 | 4 | 4 | plots/example_most_hits_0.png |
| most_hits | SPY | 2025-07-24 | 10 | 4 | 6 | plots/example_most_hits_1.png |
| most_false_signals | SPY | 2025-09-04 | 25 | 1 | 1 | plots/example_most_false_signals_0.png |
| most_false_signals | SPY | 2025-06-03 | 24 | 1 | 2 | plots/example_most_false_signals_1.png |
| most_missed_labels | SPY | 2025-03-03 | 0 | 0 | 7 | plots/example_most_missed_labels_0.png |
| most_missed_labels | SPY | 2022-02-15 | 0 | 0 | 6 | plots/example_most_missed_labels_1.png |
