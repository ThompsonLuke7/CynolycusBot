# SPY options levels from Databento OPRA: rebuild check and history purchase (2026-12-08)

**Why.** The user wants a model trained on TA + options levels first, then the order book. Live Amethyst ladders
exist only from 2026-06-12, about 61 usable sessions. Rebuilding the same levels from OPRA gives ~13× that.
The plan and budget are in
[`../es_absorption_2026-12-08/README.md`](../es_absorption_2026-12-08/README.md#free-credit-plan-proposed-2026-12-08-1527-et-nothing-bought-runs-after-the-user-raises-the-cap).
The user raised the Databento spending cap on 2026-12-08 and said to proceed.

## Fetcher ([`01_fetch_ladder.py`](./01_fetch_ladder.py))

- Contracts are chosen ex ante:
  - expiries: the next 3 weekdays, as in the live runner's `trading_expiration_buckets` (0–2 DTE);
  - strikes: every whole-dollar strike within ±45 of the prior session's SPY close (SIP minute store);
  - by OSI raw symbol. Unlisted strikes and expiries just don't resolve.
- Schemas:
  - `definition` and `statistics` over [00:00 UTC, 16:15 ET). Open interest is `stat_type` 9, published 06:30 ET
    and identical across venues (checked: the script fails if venues disagree).
  - `cbbo-1m` over 09:30–16:00 ET.
- A free `get_cost` quote comes first; the download refuses if the quote exceeds `--max-usd`.
- Raw files: `Data/research/databento/OPRA.PILLAR/{schema}/SPY_{tag}/{date}.dbn.zst` (never overwritten).
  Ledger: `Data/research/databento/manifest_opra.jsonl`.

## Rebuild check ([`02_rebuild_check.py`](./02_rebuild_check.py), [`outputs/stdout_02.txt`](./outputs/stdout_02.txt))

- Days: 5 drawn with seed 20261208 from the 51 pre-October days with full live ladders: 2026-07-29, 08-05, 09-10,
  09-25, 09-30 ([`check_days.txt`](./check_days.txt)). Cost $0.19.
- Every half hour 10:00–15:30, the live ladder snapshot was compared with a rebuild. The rebuild used OPRA open
  interest and Black-Scholes gamma/vega from the quote mid at the SIP SPY price (r 4%, q 1.2%). Both went through
  the live level code (`build_gamma_ladder`, `_core_levels_from_ladder`, ±4% window, magnet quantile 0.90).
- Pass rule, fixed before running: call wall, put wall and nearest magnet each match exactly ≥ 80% of the time, and
  the gamma flip is within $1 ≥ 80% of the time.

| | Call wall | Put wall | Nearest magnet | Vega wall | Flip within $1 | Magnet-set overlap | Net GEX corr |
|---|---|---|---|---|---|---|---|
| IV each minute ("minute") | 98% | 92% | 92% | 93% | 95% | 0.93 | 0.999 |
| IV fixed at 09:45 ("open") | 90% | 93% | 87% | 88% | 93% | 0.88 | 0.992 |

- Open interest matched the live ladder **exactly on 100% of strikes** (calls and puts). Strikes matched 99.8%.
- Spot: live minus SIP, median $0.06. Call IV differs from Schwab's by a median of 2.8 vol points (different model
  and rate/dividend inputs). The levels still match because open interest drives them.
- **Both modes pass.** The minute mode is closer, so the history was bought with full-day quotes. That also gives
  option prices for every minute of every session.

## Purchases (2026-12-08)

| Tag | What | Sessions | Quote | Status |
|---|---|---|---|---|
| `ladder` | Rebuild check | 5 | $0.19 | done ~16:47 ET |
| `fomc` | SPY ±10 strikes, 0–4 weekday DTE, full-day `cbbo-1m` + OI, FOMC days 2016-01..2026-09 | 85 | $0.82 | done 12-08 |
| `ladder` | History 2023-03-01..2026-05-29, all trading days ([`history_days.txt`](./history_days.txt)), 6 parallel workers, $7 cap each | 815 | ≈ $32 (5-day rate) | done 12-09 01:00 ET; ledger total for `ladder` incl. check days $26.93 |
| `d34` | 3–4 weekday DTE, same strikes, OI + 09:30–10:00 `cbbo-1m` (for the D5 / Through Week scopes) | 815 | $4.15 | done 12-10 00:39 ET (one worker died on a dropped stream; retry now covers it) |

The 2010–2015 FOMC futures 1-minute bars (GLBX `ohlcv-1m`, 131 meetings, $1.91) are recorded in
[`../fomc_reaction_2026-12-08`](../fomc_reaction_2026-12-08/README.md).

## Known differences from the page the user watches

- The archive and this rebuild use 0–2 weekday DTE (the live runner). The Amethyst page defaults to **Through Week**
  (every expiry through that week's Friday: 5 expiries on Monday, 1 on Friday). The study tests the archived view.
  The 3–4 DTE pull (`d34`) was bought to rebuild Through Week and the next 5 days. Scope results:
  [level_scope_2026-12-09](../level_scope_2026-12-09/README.md). More expiries do not help, and same-day alone is as
  good or slightly better.
- **Open interest timing (2026-12-10).** `contracts()` uses only OI received before 09:35 ET, the first level mark.
  OPRA publishes it at 06:30 ET, stamped 09:31 ET in the backfill before 2023-03-28. The only later messages are
  post-close zeros on the 2023-07-03 and 2023-11-24 half days, which had broken the "venues agree" check. Values used
  are unchanged.
- Volume hotspots (Volume #1–3) use today's traded volume. OPRA `statistics` carries volume as well, but those
  levels are built from where today's trading happened. Keep them as context, not as ex-ante levels.

## Sources

No external sources. Data/API: Databento `OPRA.PILLAR` (`definition`, `statistics`, `cbbo-1m`; historical API with
`metadata.get_cost` quotes); Alpaca SIP SPY 1-minute bars; live Amethyst SPY ladder snapshots
(`Data/dealer_positioning/SPY/snapshots`, Schwab option chain).
