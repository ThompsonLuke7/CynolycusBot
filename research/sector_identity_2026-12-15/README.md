# Identity sectors: a fixed business label per company (2026-12-15)

**Why this exists.** The context block's "sector" was never a business label. It was the sector ETF a stock's last
120 daily returns correlated with best, re-picked every month
([sector history, 2026-11-27](../sector_history_2026-11-27/README.md)). That measures how a stock *trades*, not what
the company *does*. AAPL got 6 different sectors over 118 months; HD was "real estate" for 14 months. After the
March 2020 crash every stock traded like the market, so only half as many names could be placed with confidence.
The block's sector columns were then blank on 108 sessions (Apr–Sep 2020), which marks "2020" for any model
(retrain checklist #51).

**What changed.** A point-in-time identity table, `Data/research/sector_identity/sector_identity_pit.parquet`
(version `identity-sectors@1`, code `signals/group_state/identity_sectors.py`). A candidate context block was built
from it first (`Data/research/context_block/candidate_identity_sectors/`). The user approved it, and it became
**`context-block@3`** that night: every unit's arm X was re-exported (see [Adoption](#adoption-context-block3)).

## Three groupings, three questions

| Grouping | Question it answers | Changes when | Where |
|---|---|---|---|
| **Identity** (sector / industry) | What does the company do? Which industry news hits it directly? | The business pivots (SEC re-codes it) | this table |
| **Theme / narrative** | Which story is the market trading it on (AI power, GLP-1, crypto)? Crosses industries | The narrative forms or fades (months) | `themes/` (v4 hand taxonomy, dynamic themes) |
| **Exposure** (co-movement) | What does it move with or against *right now*? | Every regime; in a crash it collapses to market beta | correlation sectors, factor betas ([AI-correction study](../ai_correction_groups_2026-11-27/README.md)) |

Moving opposite to something (oil up, airlines down) is a signed exposure. No sector or theme label can express it.

## How the label is built

1. **SEC SIC as of each filing.** The SUB table of SEC's quarterly Financial Statement Data Sets records the SIC
   code on every XBRL filing. 2016Q1–2026Q3: 284,037 filings by 13,194 filers. Raw `sub.txt` files are kept immutable
   in `Data/raw/sec_fsds_sub/` (`01_fetch_fsds_sub.py`). Point-in-time check: MicroStrategy is 7372 (software) in
   the 2017 files and 6199 (finance services) from 2025.
2. **Month rule.** The SIC of the latest filing made *before* the month starts. Before a filer's first filing in
   the data, its first filing's code; a filer with no XBRL filing, its current SEC code. Securities map to SEC
   filers through `pit_security_cik_map.parquet` (dead names included).
3. **SIC → sector.** A fixed range table (`SIC_RULES`), named by the 11 SPDR sector ETFs. It was written before any
   result. One revision followed the Yahoo cross-check, still before any return result and changing labels only:
   four codes where ≥ 80% of ≥ 8 current filers sit in one other sector were moved for everyone (3533 oilfield
   machinery → XLE, 3559 semicap machinery → XLK, 3823 instruments → XLK, 7900 entertainment → XLC).
4. **Survival neutrality.** One rule for every company, alive or dead:
   - Securities SEC cannot be mapped to take the monthly correlation sector (`label_source = correlation`). 97% of
     them are dead today, against 33% of mapped ones, so "no sector" would otherwise mean "will delist".
   - Yahoo's modern sector exists only for companies that still trade. It is carried as information
     (`modern_sector`, `modern_industry`) for inspection, news mapping and live grouping, and never replaces the
     label. A first version did let it replace the label (`02_results_v0_rules_and_yahoo_override.txt`).
     It was dropped because survivor-only labels make sector groups survivor-enriched in history.

## Results (`02_results.txt`, `03_results.txt`)

On the block's own liquid universe (top 1,500 by dollar volume, as of each month):

| Check | Result |
|---|---|
| Labelled | 99.7–100% every year (SEC 92.9% in 2017 → 98.5% in 2026; the rest from correlation) |
| Stability | 0.047% of security-months change sector; 43 changes among liquid names in 10 years |
| Large names | AAPL, MSFT, AMZN, HD, LLY, JPM, XOM: one sector for all 129 months (correlation: up to 6) |
| Members per sector | Apr–Sep 2020 minimum 44 (XLC) to 244 (XLK); all ≥ 20 in every complete month |
| Agreement with Yahoo sector | 84.8% of today's names (83.8% before the four-code revision, so 84.8% is partly in-sample) |
| Agreement with correlation sector | 52.9% overall; 73.7% on confident rows; 13–15% in 2020Q2–Q3 |
| Survival check | no label: 0.03% of alive-today rows vs 0.7% dead-today (mostly SPAC shells, a fact at the time) |

**The changes are dated pivots and re-codes:** MSTR software → finance 2025-03, MARA 2021-04 and 2024-09, RIOT
biotech → software 2021-04 → finance 2023-04, MMAT oil & gas → semis 2021-09, SBET 2026-04.

**Candidate block vs @2:**

| Column | @2 | Candidate |
|---|---|---|
| Market sector columns, blank sessions | 136 (one run of 108, 2020-04-01..09-02) | 35 (no run longer than 8) |
| Sector-group columns, blank share in 2020 | 28.7% | 1.0% (≤ 3.7% in every year) |
| Stock's own columns | n/a | identical, same 11,161,683 rows |
| `ctx_mkt_sectors_weak`, correlation with @2 | n/a | +0.83 on common sessions |

## Known limits

- **SIC is coarse.** It files GOOGL/META under programming services (XLK), V/MA/PYPL under business services (XLI),
  cruise lines under water transport. The label takes each code's usual sector and never patches single names;
  `modern_sector` has today's view.
- **SEC re-codes lag pivots.** RIOT pivoted to bitcoin in late 2017, and SEC re-coded it in 2021. A pure re-code
  (BKNG 2019, HON 2019) also moves a name.
- **Label source still differs by survival.** 21% of dead-today liquid rows use the correlation fallback, against
  0.8% of alive ones. That is far weaker than a blank, but it is not zero.
- **XLC started 2018-06-19.** Communication-services names have no vs-sector trend until it has 50 sessions
  (0.48% of rows, 2017–2018-08).
- **`ctx_sector_margin`** was all NaN in the candidate (an identity has no margin). @3 removed it.
- **Separate small regime blank (not sectors).** On 15 sessions (2020-08-25..09-02, 2021-11-05..16) every sector's
  `n_flags` is blank in both blocks. These were relentless rallies with too few SPY down days for the 20-session
  down-capture ratio.
- The last month in the table (2026-10) is partial (bars end 2026-09-24).

## Adoption: context-block@3

The user approved it on 2026-12-15 ("make the next iteration"). It ran that night through
[04_adopt_v3.sh](./04_adopt_v3.sh) (resumable; log `logs/04_adopt.log`). The swing30@4 export planned for that night
had not started by then, and nothing else was running, so it went ahead without waiting.

**Code**
- `feature_block.py`: `BLOCK_VERSION = "context-block@3"`; sectors come only from the identity table (handing it
  the old correlation table raises); `ctx_sector_margin` is gone. The manifest records `identity-sectors@1` and
  the table's sha256.
- `build_1h_clock.py`: matrix `momentum-htf-1h@3`.

**Unit versions** (base features, rows, labels and folds unchanged; only arm X's sector columns move)

| Unit | Before (config hash) | Now (config hash) | Rows, features |
|---|---|---|---|
| SPY daytrader | spy-daytrader-retrain@7 (5a36d2c5) | @8 (bc644f1f) | 929,449, 1,196 |
| swing 30m | swing-30m-retrain@3 (3ddf814f) | @4 (e08e1307); same IEX matrix, so the SIP rebuild becomes @5 | 18,077,129, 137 |
| momentum/HTF 1h | momentum-htf-1h-retrain@2, matrix @2 (8ac0d0c5) | @3, matrix @3 (66da001d) | 10 years, 90 |
| Meta | meta-ranker-retrain@6 (93c2bbf1) | @7 (c712241f) | 2,569,500, 31 |
| SPY levels | spy-levels@1 (e3e3a3bc) | @2 (43377ae7): a dated pre-run amendment to [its pre-registration](../level_scope_2026-12-09/08_ml_preregistration.md) | 66,755, 43 |

**Checks** ([04_compare_parts.py](./04_compare_parts.py), JSON in `out/`)
- The @3 block equals the reviewed candidate on every column of all 11,161,683 stock rows and 2,445 sessions,
  except the dropped margin column (`compare_block_*.json`).
- 1h matrix @3 vs @2, all 10 years: same rows in the same order. The only columns that changed are the 11 sector
  columns: 9 stock-level (sector-group, vs-sector trend, code) and the 2 market sector counts. The stock's own
  columns, breadth, votes, features, labels and `closes.parquet` are identical (`compare_matrix*.json`).
  Coverage on the matrix rows:

  | Column | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | `ctx_sec_breadth20` @2 | 0.986 | 0.986 | 0.928 | **0.706** | 0.967 | 0.955 | 0.956 | 0.964 | 0.906 | 0.973 |
  | `ctx_sec_breadth20` @3 | 0.988 | 0.992 | 0.992 | 0.988 | 0.981 | 0.994 | 0.996 | 0.996 | 0.995 | 0.997 |
  | `ctx_mkt_sectors_weak` @2 | 0.964 | 1.000 | 1.000 | **0.572** | 0.968 | 0.996 | 0.988 | 0.984 | 0.984 | 1.000 |
  | `ctx_mkt_sectors_weak` @3 | 0.964 | 1.000 | 1.000 | 0.972 | 0.968 | 0.996 | 0.988 | 0.984 | 0.984 | 1.000 |
  | `ctx_stk_vs_sec_slope20` @2 | 0.987 | 0.991 | 0.991 | 0.989 | 0.981 | 0.995 | 0.996 | 0.996 | 0.994 | 0.996 |
  | `ctx_stk_vs_sec_slope20` @3 | **0.959** | 0.975 | 0.992 | 0.988 | 0.981 | 0.994 | 0.996 | 0.996 | 0.995 | 0.997 |

- Kit bundles vs the ones they replace (`compare_bundle_*.json`): same rows in the same order in every part. The
  only columns that changed are arm X's sector columns: the 2 market counts for SPY and levels, and all 11 for
  swing and Meta. SPY's `ctx_mkt_sectors_weak` coverage goes from 0.943 to 0.985. Levels stays at 0.989: its rows
  start in 2023, after the 2020 gap.
- **New, smaller marker: XLC before launch.** @3 labels telecom and media names as communication services (XLC)
  from 2017. The fund launched 2018-06-19, so those names have no vs-sector trend until it has 50 sessions:
  2.8 pp of 2017 rows and 1.6 pp of 2018 rows in the liquid universe. Under @2 no name could be assigned XLC before launch,
  so the gap is new. It is far below the 10 pp coverage flag and carries no future information, but a tree can
  still tell those rows' era. Next variant if arm X is kept: an XLC stand-in before launch. Either the members'
  own equal-weight level, or an older communication-services fund such as VOX (not in the PIT bar cache; its
  history and index changes would need checking first).
- **Era scan of the live kit** (`history_backfill_2026-12-14/check_coverage.py`: a feature is flagged when its
  yearly coverage spreads by more than 0.10; `out/coverage_summary.json`). On 2026-12-14 (@2) it flagged 8 arm-X
  sector features in momentum, the same 8 in Meta, and both sector counts in SPY. With @3 it flags **none** in
  those three units. Swing still flags 2 base features, `distance_to_gap_above/below` (2021 coverage 0.73/0.88).
  They were already flagged on 12-14, @3 did not touch them (identical columns), and they are a regime blank of the
  same kind as #51: in a one-way rally there is no unfilled gap above.

**Archived, not deleted**
- 1h matrix @2: `strategies/momentum_expansion/data/training_export_1h_clock_v2_ctx2_20261214` (6 GB).
- Kit @2 (all five bundles): `Data/retrain_kit/_archive/cynolycus_retrain_ctx2_20261215` (17 GB). The swap happened
  at 02:00 ET on 12-16, after 15 minutes with no `research/swing_*` job running. The swing_trees /
  swing_verification research (another session) froze the @2 unit configs as JSON and reads bundles from the live
  kit path. A rerun of it now fails its config-hash check against the @3 kit. It does not mix the two: point its
  `KIT` at the archive to reproduce on @2.
- Block @2: `Data/research/context_block/context_block_v2_*` (still in place; nothing reads it now).

**Reproduce**

    PYTHONPATH=. .venv/bin/python research/sector_identity_2026-12-15/01_fetch_fsds_sub.py
    PYTHONPATH=. .venv/bin/python research/sector_identity_2026-12-15/02_build_and_validate.py > research/sector_identity_2026-12-15/02_results.txt
    bash research/sector_identity_2026-12-15/04_adopt_v3.sh     # block, matrix, checks, kit, swap, coverage

A nightly live build of the table (current SEC codes and the correlation fallback) is needed only if an arm X wins.

## Sources

- U.S. Securities and Exchange Commission, Division of Economic and Risk Analysis, *Financial Statement Data Sets*
  (quarterly SUB/NUM/TAG/PRE files, 2016Q1–2026Q3 used), files at
  `https://www.sec.gov/files/dera/data/financial-statement-data-sets/{YYYYqN}.zip`; landing page
  https://www.sec.gov/dera/data/financial-statement-data-sets. The "SIC as of the filing date" reading was checked
  on the data (MSTR above). The SEC's field-definition document was not opened in this session (incomplete).
- U.S. Securities and Exchange Commission, EDGAR submissions and full-text search, through the existing
  `pit_security_cik_map.parquet` ([fundamentals study, 2026-12-01](../fundamentals_2026-12-01/README.md)).
- Yahoo Finance company profiles (`sector`, `industry`), snapshots dated 2026-06-05..2026-11-16, already in the
  repo (`themes/dynamic_theme/profiles.py`); used only as a cross-check and an information column.
- Sector ETF bars (Select Sector SPDR funds) from the PIT research cache (Alpaca SIP daily bars).
