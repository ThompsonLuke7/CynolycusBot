# Does the ES order book show absorption and dispersion at levels? Holdout data (2026-12-08)

**Question (user, 2026-12-08).** The user's hypothesis: the futures book helps because it shows *absorption* and
*dispersion* at levels.
- Absorption: aggressive orders hit a level and are soaked up by resting orders, so price does not go through.
- Dispersion: resting liquidity thins out or pulls away, so price breaks.

The 62-session study ([`../es_book_levels_2026-12-06`](../es_book_levels_2026-12-06/README.md)) tested resting
walls only. Its one lead (TA + options + ES wall, +12.5 pp excess hold on 34 touches) was found after seeing results
and needs unseen sessions. This folder buys those sessions first and keeps them unseen.

## Data purchase (fixed 2026-12-08 12:21 ET, before any download)

- Selection rule: [`01_select_days.py`](./01_select_days.py).
  - Pool: 784 full sessions, 2023-04-03..2026-05-29, excluding the 62 already held.
  - Strata: 4 periods × tercile of the prior session's VIX close. Shuffled with seed 20261208, then taken round
    robin across the strata.
  - Ex-ante only: no outcome or day type is used.
- Free cost quote for the first 60 candidates: $61.47 (median $0.95, max $1.96). Report:
  `Data/research/databento/cost_reports/GLBX.MDP3_mbo_ES.v.0_quote60_20261208T1220.csv`.
- Bought: the first 43 candidates ([`buy_days.txt`](./buy_days.txt)), quoted at $43.67. That is 4/4/4 per stratum
  in 2023 and 2024, and 3–4 in 2025 and 2026 H1.
  - Same source and window as the 62-session study: Databento `GLBX.MDP3` MBO, `ES.v.0`, [00:00 UTC, 16:15 ET).
  - Fetched with `scripts/research_data/fetch_databento.py --download --max-usd 44`.
- Credit ledger (expected): $125 signup credit; spent before $72.82; this purchase $43.67.

**What happened (12:27 ET).** Databento refused the 8th download with `402 account_insufficient_funds`. Only the
first 7 sessions landed:

| Session | Contract | Cost |
|---|---|---|
| 2023-06-01 | ESM3 | $0.95 |
| 2023-08-14 | ESU3 | $0.93 |
| 2023-05-22 | ESM3 | $0.74 |
| 2024-12-23 | ESH5 | $1.16 |
| 2024-05-24 | ESM4 | $0.84 |
| 2024-11-08 | ESZ4 | $0.69 |
| 2025-11-24 | ESZ5 | $1.64 |

- Total $6.95; the manifest now totals $79.69.
- ~~So the usable credit was about $80, not $125.~~ **Correction (15:25 ET):** the 402 came from the account's
  monthly spending cap, which the user had set. About $45 of the $125 free credit remains; the user will raise the cap.
- The FOMC study's 1-minute fetch was stopped before any download, so nothing was billed there.
- The remaining 36 sessions cost about $1 each. The user's rule: use the free credit first; paid spend only if
  experiments look promising.

## Free-credit plan (proposed 2026-12-08 15:27 ET; nothing bought; runs after the user raises the cap)

The user asked how to split the ~$45 left, with TA + options levels first and the order book after. Costs are
from today's free `get_cost` quotes, except the FOMC option-quote line, which is estimated from the ladder rate.

| Order | Data | Purpose | Cost |
|---|---|---|---|
| 1 | SPY options ladder (OI + opening quotes) on 5 days that also have live Amethyst ladders | Gate: rebuilt walls/magnets must match live before step 2 | ≈ $0.30 |
| 2 | Same ladder, 2023-03..2026-05 (≈ 790 sessions) | TA + options level training set (13× today's 61 days) | ≈ $28 |
| 3 | OPRA `cbbo-1m`, SPY 0–2 DTE ladder, 85 FOMC days 2016–26 | FOMC long-volatility (straddle) test | ≈ $2.50 (estimate) |
| 4 | GLBX ohlcv-1m ES/ZN/ZT/ZQ, FOMC days 2010–15 | +46 meetings for the FOMC study | ≈ $1.60 |
| 5 | ES MBO, ~12 more of the 36 remaining holdout sessions | Book layer; held until the absorption measures are designed on the 62 old sessions | ≈ $12 |

- **Status (2026-12-08 evening, user raised the cap and said proceed):** step 1 passed (OI identical on 100% of
  strikes; walls/magnets 87–98%) and steps 2–4 were started; see
  [`../options_levels_2026-12-08`](../options_levels_2026-12-08/README.md). Step 2 was bought with full-day quotes
  (≈ $32 instead of $28). Step 5 (ES) is still held.
- Free and already on disk: SPY SIP 1-minute bars 2016+ (TA levels); SPY SIP trades + NBBO for 216 sessions
  2022-01..2026-12, including all 62 old ES-study sessions (a free absorption layer: volume traded into a level
  while the quote holds).
- The ladder was specified as 0–2 DTE; the Amethyst view the user watches is "Through Week". Step 1 compares
  against the live view and widens the expiries if needed (re-quote first).

## Holdout rule

- The 43 sessions are a holdout. Until the absorption/dispersion pre-registration is written and committed, no
  touch outcome, hold rate or P&L is computed on them.
- Allowed before then: data-fitness checks only (record counts, snapshot at 00:00 UTC, contract, gaps).
- Absorption and dispersion measures are designed on the 62 old sessions. That work is exploratory; its outcomes are
  already known.
- Options levels for these sessions must be rebuilt from OPRA open interest. Live Amethyst ladders start 2026-06-12.
  The rebuild is checked first against live ladders on days that have both.
- SPY 1-minute bars (Alpaca SIP, free) supply TA levels and the SPY side.

## Sources

No external sources. Data/API: Databento `GLBX.MDP3` MBO (historical API, `metadata.get_cost` for quotes);
Schwab `/pricehistory` daily `$VIX` (`Data/research/day_type/raw/schwab_daily_indices_20261208.parquet`).
