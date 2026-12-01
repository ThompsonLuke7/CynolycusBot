# PIT sector history (research), built 2026-11-27

`build_pit_sector_history.py` writes `Data/research/sector_history_pit/sector_assignments_pit.parquet`. It applies the
live resolver's rule (best 120-session correlation vs the 11 SPDR sector ETFs), using only sessions before each month.

| Check | Result |
|---|---|
| Coverage | 8,007 securities, 2017-01..2026-10, median 6,385 names a month (4,332 in 2017, 8,007 in 2026) |
| Known names (18 large caps) | 93.5% agree with their GICS sector. The worst are HD 69% and GOOGL 75%: mega caps trade like XLK. |
| Stability | 21.8% of names change sector from one month to the next |
| Confidence | median correlation 0.37; **66% of assignments beat the runner-up by less than 0.05** |

**Use with care:**
- Large, clean names are assigned well.
- Most small and mid caps are ambiguous and churn monthly.
- For conditional tests, either keep only confident rows (margin ≥ 0.05) or smooth the assignment (e.g. the modal sector over the trailing 3 months).
- Treat it as "trades like" a sector, not a GICS label. SEC SIC codes (free, by CIK, covering dead names) would be the cross-check.
