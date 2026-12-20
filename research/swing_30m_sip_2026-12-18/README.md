# swing_30m retrain moved from IEX to SIP bars (swing-30m-retrain@5)

User 2026-12-18: *"why are we keeping swing 30min on iex? ... now that we are live with sip shouldnt it be fine?
if its fine then please rebuild the matrices that need the data update."*

## Answer

Yes, SIP is fine for 30m, and it's better data. The reason for staying on IEX was that live 30m reads
Alpaca IEX bars, and the free Alpaca SIP feed refuses the newest 15 minutes, which is too late for a model that
decides at every 30-minute bar. The Schwab level-one stream solves that: it matches SIP volume (98.9-101.5% a day)
with no delay, and the recorder has been turning it into minute bars since 2026-12-14
([live feed study](../live_feed_sip_vs_schwab_2026-12-14/README.md)). The 12-17 nightly check judged 2,707 names at
1.03x SIP volume, with minute correlation 0.998.

Only swing_30m needed rebuilding. Every other unit in the retrain kit already trains on SIP:

| Unit | Training bars |
|---|---|
| spy_daytrader @8 | SIP minute grid (spy-minute-grid@2) |
| momentum_htf_1h @3 | SIP session bars (`Data/research/session_bars_sip_adj`) |
| meta_ranker @7 | the same 1h-clock SIP matrix + SIP daily regime panel |
| spy_levels @2 | SIP SPY minutes |
| **swing_30m @4 → @5** | **IEX 30m store → SIP 30m store** |

## What was done

1. **Matrix rebuilt** with the same pipeline and the same universe file (1,152 names), only the bar store changed:
   `rebuild_swing_30m --raw-dir Data/research/bars_30m_sip_split --universe-csv
   Data/research/swing_30m_wide_20261214/universe.csv --out Data/research/swing_30m_sip_20261218`
   ([rebuild.log](rebuild.log)). It took 29.7 min with a peak of 0.7 GB, wrote only under the new folder, and made no API calls.
   The SIP store was fetched on 2026-12-15 by `scripts/research_data/fetch_swing_30m_sip.py` (1,152/1,152 names,
   0 empty), using the IEX store's own rule: split adjustment, bar starts 09:30-16:00 ET.
2. **Unit @5** (`strategies/model_training/retrain/swing30.py`): `source` is now the SIP matrix, and the new
   `raw_30m_dir` makes the replay's entry/exit prices come from the same SIP store. Before this change the export
   always priced trades from the live IEX store. The export now refuses a matrix whose manifest names another store
   (new test `test_swing30_export_refuses_a_matrix_from_another_bar_store`).
3. **Kit re-exported** for swing_30m only ([kit_export.log](kit_export.log): 1 h 26 min, peak 16.2 GB, beside the live
   server). The @4 IEX bundle is kept in `Data/retrain_kit/_archive/swing_30m_v4_iex_20261216`.
   - Bundle @5: 20,271,885 rows (@4: 18,077,129), 1,152 names, 2021-02-02..2026-09-30.
   - Label rates long 16.4% and short 16.3% (@4: 17.2% / 17.1%). Context coverage 94.4%.
   - Rest-of-session leak screen max |rho| 0.033 (limit 0.25).
   - 135 features kept. Hygiene now also drops `true_range_pct` (= high-low range once bars have no gaps) and
     `spy_regime_score` (duplicates `market_regime_proxy`).
4. **Checks.** [kit_check.py](kit_check.py): every unit's bundle matches its code and all 5 will run; the kit's
   code equals the repo's; every parquet reads; the kit is 19.3 GB. A smoke run ([smoke.log](smoke.log): first 150
   tickers, 2.67M rows, 1 fold, 20 trees, CPU) went through the Colab entry point `xsec.run`: leak screen passed and
   all four variants wrote a report, a replay and a final model. It's a code check only; its numbers mean nothing.

## IEX vs SIP check ([compare.py](compare.py), [out/compare.json](out/compare.json))

Raw bars use 80 random names (seed 0). Matrix rows use the same 80 names, plus the whole-matrix totals.

| Check | Result |
|---|---|
| Bars, SIP vs IEX (80 names) | 1,568,747 vs 1,400,588: **10.7% of SIP bars have no IEX bar** (nothing traded on IEX); worst RCAT 60%, CRVS 62%, RDW 68% coverage |
| Close, IEX vs SIP, same bar | median 5.3 bp; 95th percentile 32 bp (median over names) |
| Volume, SIP / IEX | about 20x every year (17-24x by year; median bar 23x) |
| Matrix rows | 21,069,688 SIP vs 18,803,371 IEX; 1,152 vs 1,151 names (UVXY was dropped entirely on IEX) |
| 09:30 bars (checklist #47) | present: 7.5% of SIP rows (7.8% IEX); no feature is blank on the first bar only |
| Blank rate changes > 1 pp | none |
| Labels, same (ticker, bar) | 86% identical; long/short pivot share 16.2% each (IEX 17.2%) |
| Feature rank correlation IEX vs SIP | median 0.95 over 119 features; 37 below 0.9 |

The features that diverge most are volume features (relative volume 0.63, OBV/AccDist slopes 0.64-0.66, volume
z 0.68), as expected at 20x the volume. Some price features also shift: 16-bar relative strength vs SPY (0.69),
close location in the bar (0.77), and gap 0.88. On IEX a thin name's "16 bars" spanned more clock time because
bars were missing, and its open and close were the first and last IEX prints rather than the market's. SIP removes both
distortions, so the IEX-trained live models and their results don't carry over to @5.

## Before @5 can go live (not done here)

- **Switch live 30m bars to the Schwab/SIP bars in the same release as the model** (checklist #50). Today live
  `LiveSwingFeatureBuilder.sync_recent_bars` pulls Alpaca **IEX** 30m bars.
- ~~**Collector coverage:** 57 of the 1,152 swing names missing~~ **Done 2026-12-18 (same day).** Correction: the 57
  compared against the names *recorded* on 12-17. Against the actual subscription only **33** were missing (32 still
  trading: TQQQ, SOXL, KRE, GDX, HYG, IBIT, UVXY, VXX, EEM, FXI, LQD, TSLL, AMC...; the collector took only names
  marked eligible in the shared universe). The other 24 (EA, WBD, ROKU, PSTG, QRVO, HOLX, MRO, PSKY, AES, TECH...)
  **no longer trade** (acquired/delisted): no daily bar for 1-8 months and no Schwab bar on 12-16/17.
  The collector now requires every swing model name (`swing_model_tickers()`) and skips any name whose last daily bar is
  more than 5 days behind the shared file's newest (`minute_bars.stale_names`). That freed 92 dead slots (90 of 91 such
  names sent no bar; SATS was the one exception and is dropped too). New list: 2,828 names + 32 fixed = 2,860 of
  Schwab's 3,000, all 1,128 still-trading swing names included. Live from the recorder restart after the 12-18 close.
- Parity check of live vs research features on one recorded session, as for every retrained model (#34).

## Limits

- Still today's 1,152 names, not point-in-time (unchanged from @2-@4).
- The SIP store ends 2026-12-14. The export cuts at 2026-10-01 (sealed window), so this has no effect on training.

## Sources

- Alpaca, [Historical stock bars](https://docs.alpaca.markets/us/reference/stockbars) (`feed=sip`/`iex`,
  `adjustment=split`, 30-minute bars), undated documentation. Local stores; no new pulls today (SIP store fetched
  2026-12-15).
- Charles Schwab, Trader API streaming (LEVELONE_EQUITIES), as measured in the
  [live feed study](../live_feed_sip_vs_schwab_2026-12-14/README.md#sources). No new pulls; the 12-17 nightly
  check file was read locally.
- No papers or other external claims.
