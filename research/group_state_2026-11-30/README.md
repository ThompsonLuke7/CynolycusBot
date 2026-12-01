# Group state: AI-trade shadow log + historical-test pre-registration (2026-11-30)

User request (2026-11-29): a system that recognises when a group such as the AI trade is
deteriorating, using price, news and macro context, so modules can cut long exposure or lean short
without the user watching all day.

## What exists now

| Piece | Where | Status |
|---|---|---|
| Pre-registration of the historical test (H1 continuation, H2 beyond momentum, H3 module policy), rules frozen before any value was computed | `PREREG.md` | written; test **not run yet** |
| Narrative basket `ai_trade_v1`: a mechanical rule over the June-2026 v4 taxonomy (no hindsight). Core of 159 names, 6 subgroups, 2 adjacent groups. | `signals/group_state/baskets.py` | frozen 2026-11-30 |
| State rule `group-state@1` (causal components, 4 flags, label) | `signals/group_state/state.py` | 8 tests pass |
| Context: news tone (only news available by the cutoff; tone with and without price recaps), market regime, credit/banks, rotation board | `signals/group_state/context.py` | — |
| Nightly shadow log (append-only, no trading) | `signals/group_state/shadow_log.py`, post-stamp step in `scripts/nightly_data_readiness.sh` | first rows 2026-11-30 (session 11-25) |
| Descriptive reconstruction since 2024-06 | `Data/research/group_state_shadow/reconstructed_history.parquet`, `01_reconstruction_timeline.py` | see below |

## Logs (`Data/research/group_state_shadow/`)

| File | What it holds |
|---|---|
| `group_state_log.parquet` | One row per (session, group). Groups: `ai_core`, `ai_exposure` (core plus 84 exposure names), compute_semis, semicap_memory, networking_optical, neocloud, hyperscalers, datacenter_physical, ai_power, ai_software. Each row has the components, flags, the SPY label (pre-registered) and the QQQ label (description). |
| `context_log.parquet` | One row per session: AI-core news count and tone, regime, `xlf_vs_spy_20`, `hyg_vs_iei_20`, rotation leaders and laggards. |
| `rotation_log.parquet` | Every v4 theme's and sector ETF's 20-session relative slope and breadth. |
| `membership/YYYY-MM.parquet` | The month's frozen members, with AI loadings. |

## First forward row (session 2026-11-25; logged late, because the cache lacked 11-27 when it ran)

`ai_core` was BREAKDOWN (3 flags: relative slope −15%, breadth 0.09, lower highs 0.82). Every
subgroup was BREAKDOWN except datacenter_physical, which was WEAKENING.

| Context | Value |
|---|---|
| Regime | CRISIS 7/7 |
| AI-core news net tone (5 sessions) | −0.12 |
| XLF vs SPY, 20 sessions | +7.9% |
| Rotation leaders | travel, homebuilders, telecom, restaurants, apparel |
| Rotation laggards | neocloud, crypto, nuclear, renewables, semicap |

## Reconstruction (description only; filled below)

`01_reconstruction_timeline.py` ran after the rule was frozen; its output is in
`01_reconstruction_timeline_stdout.txt`.

**Read with care:**
- The AI basket is hand-picked.
- 2026-05-15 onward is the sealed window.
- The windows overlap.
- So this is **not** evidence for H1. It shows how the frozen rule behaves and is a bug check.

- **The 10-06 top:**
  - `ai_core` was NORMAL on 10-06 and first turned BREAKDOWN on **10-14**, six sessions after the
    top and right after the CoreWeave debt panic. It stayed BREAKDOWN through 11-25.
  - neocloud, ai_power and datacenter_physical flagged on 10-07; ai_exposure on 10-09; semis,
    semicap and networking on 10-14; hyperscalers (STRONG on 10-06) and ai_software on 10-16.
- **A false alarm before it:**
  - `ai_core` was BREAKDOWN from 08-21 to 09-11. It then recovered (relative slope +11.5% by
    10-02) and rallied into the top.
  - A short on the August signal would have been squeezed for about 4 weeks before the real
    decline.
- **Mean next-20-session move relative to SPY, by state, 2024-06..2026-11:**

  | State | Days | Mean | Median |
  |---|---|---|---|
  | STRONG | 151 | +4.1% | +4.9% |
  | NORMAL | 254 | +2.1% | +2.9% |
  | WEAKENING | 51 | +0.8% | −1.1% |
  | BREAKDOWN | 143 | +0.0% | −0.2% |

  The ordering is monotone: the state ranks what comes next. But BREAKDOWN was about flat, not
  negative. On this group, that points toward "don't be long" (H3a) more than toward a profitable
  short (H3b).
- **Earlier drawdowns:**
  - Feb–Apr 2025: BREAKDOWN for 9 weeks running, caught.
  - Jul–Aug 2024 unwind: flagged only in mid-August, late, and then recovered.
  - Jan 2025: WEAKENING only.
- The weekly row labelled 2026-11-27 holds the last cached session, 11-25.

**Next:** run the pre-registered historical test on the mechanical groups, validation only.

## 2026-11-30 afternoon: user cross-check, multi-scale, fixes

- **The user is right about AMZN** (`02_hyperscalers_by_stock.py`).
  - The 7-name `hyperscalers` subgroup (v4 mega-cap ∩ AI themes) holds NVDA, AVGO and ORCL, and they
    drove its 10-16 BREAKDOWN.
  - AMZN: −3.7% from 10-06 to 11-20; at worst −15% below its 2026 high; now −9.5%. On its own it was
    BREAKDOWN on only 4 of 38 sessions.
  - MSFT never flagged.
  - A group label can hide members that are holding up. Hence H4 (stock level) and a stock scale in
    the shadow log.
- **Multi-scale shadow (live from tonight's nightly):**

  | Scale | Source |
  |---|---|
  | Market | the 7-vote regime (context log) |
  | Sector | `sector:<ETF>` groups, confident correlation sectors, same rule as Family A |
  | AI group | subgroups, as before |
  | Stock | `stock_state_log.parquet`: every liquid stock's own state plus its sector and AI groups |

  Sandbox check for 11-30 (the bar may have been partial): AMZN NORMAL, NVDA/ORCL/NBIS BREAKDOWN,
  XLE sector BREAKDOWN, XLK WEAKENING.
- **Partial-bar bug.**
  - The server's startup catch-up (10:50 ET) logged 11-30 mid-session.
  - Fixed: the logger stops at the last completed session (tested).
  - The bad rows are in `quarantine_*.parquet` with the reason; tonight's nightly logs 11-30 cleanly.
- **Restart verified (11-30):**
  - 30m exits-only: 20 entries skipped with the freeze reason.
  - SPY context: 36/36 decisions used the correct VIXY bar (11-25: 13/38); GA inputs archived (373 columns).
  - Postgres healthy; daily bars current to 11-30.

## Historical test results (validation 2017-01..2026-05-14, pre-registered; `03_*`, `05_*`)

There were 2,907 group-months: residual-PCA baskets (Family B, primary) and confident correlation
sectors (Family A). The table shows the mean h=20 return relative to SPY.

| Test | Family B (PCA baskets) | Family A (sectors) | Pass? |
|---|---|---|---|
| **H1** BREAKDOWN mean | +0.00% [−0.57, +0.55], MDE 0.81%; beats placebo 7.5% (i.e. *above* most shifted draws); 3/6 blocks negative | −0.11% [−0.53, +0.34], MDE 0.63%; placebo 40%; 3/6 | **no**, measured null |
| H1 BREAKDOWN − NORMAL | +0.28% [−0.29, +0.80] | +0.14% [−0.37, +0.62] | (BREAKDOWN no worse than NORMAL) |
| **H2** n_flags coefficient beyond 20/60-session group momentum | +0.0004 [−0.0017, +0.0026] | +0.0017 [−0.0007, +0.0041] | **no** |
| **Variant** BREAKDOWN2 = F_trend & F_breadth (the pre-registered fallback) | +0.14% [−0.58, +0.82], MDE 0.98%; above 99.5% of placebo draws | +0.09% [−0.45, +0.59], MDE 0.74% | **no** |
| **H4a** stock BREAKDOWN − stock NORMAL/STRONG, inside BREAKDOWN sectors | — | **+0.58% [+0.10, +1.05]**; positive in 6/6 blocks; beats all 200 placebo draws | **no**: the *opposite* sign |
| H4b stock BREAKDOWN while its sector is NORMAL/STRONG | — | −0.42% (n = 202,637) | reported only |

- **H3 is not run:** the pre-registration interprets it only if H1 passes.
- **H4 rerun, 2026-12-01** (`06_h4_coverage_fix.py`), after fixing `stock_components`, which had counted
  sessions before a listing as flat history: identical rows and the same +0.58%; CI [+0.08, +1.04];
  placebo 0%. The bug never reached H4 (PREREG deviation log).
- **Exploratory** (not pre-registered), plain 20-session group momentum from the same rows:
  - rank IC −0.013 [−0.064, +0.043] (Family A) and −0.010 (Family B);
  - top-3 minus bottom-3 groups: +0.02% and −0.03% per 20 sessions, with MDE 0.8–1.0%.
  - Nothing there either.

**Conclusion under the pre-registration:**
- Both the 4-flag state and the 2-flag fallback are measured nulls, with MDEs of 0.6–1.0% per 20
  sessions. If anything they lean the other way (mild reversal). So the class "a price-only group
  state predicts continued group underperformance over 1–4 weeks" is **exhausted**.
- The AI basket's Oct–Nov behaviour and its monotone in-sample ordering (`01_*`) do not generalise to
  mechanically defined groups.
- At the stock level, names that broke down inside broken sectors *bounced* relative to names that
  held up. That is the one-month reversal effect. It is robust across blocks, but it is exploratory
  (the sign was the reverse of H4) and needs its own pre-registration before anyone uses it.
  Costs (0.15–1% round trip) would take most of +0.58%.

**What this does not cover** (still open, forward only):
- news and narrative flow (2026-only data);
- the user's catalyst read, for example "no positive catalysts plus negative macro";
- other horizons (intraday, or 2–6 months);
- the 4H clock (H5, below).

## H5: 4H clock (`04_h5_4h_clock.py`, Family A, validation)

| | 4H clock | Daily clock |
|---|---|---|
| H1 BREAKDOWN mean h=20 | +0.00% [−0.42, +0.43], MDE 0.62%; placebo 34%; 3/6 blocks negative | −0.11% [−0.53, +0.34] |
| Onsets scored | 577 | 500 |
| False-alarm rate (group then beat SPY over 20 sessions) | 43.5% | 47.2% |
| Lead | 432/500 daily onsets had a 4H BREAKDOWN in the prior 20 sessions; median 11 sessions | — |

- **Decision rule: the daily clock stays** (`prefer_4h = false`, because the 4H clock fails H1).
- The faster clock does fire earlier. But neither clock's flag is followed by underperformance more
  often than a coin flip, so earlier flags add nothing.
- The lead figure is generous: the 4H clock is in BREAKDOWN on about 30% of bars, so a flag "within
  the prior 20 sessions" is common anyway.

## Where this leaves the user's goal

The user's goal: reduce long exposure, or lean short, on a group once its conditions deteriorate.

1. **Prediction from price alone:**
   - Group trend, breadth, capture and lower highs, on daily or 4H bars, with 4 flags or 2: none
     predicts the next 1–4 weeks across 2017–2026.
   - The Oct–Nov AI decline was a real case where it worked; across many groups such cases are
     matched by groups that bounced.
   - **Do not wire group state into module trading policy.**
2. **What remains testable:**
   - news and catalyst flow (forward only, in the shadow log; first read 2027-05-31);
   - the stock-level reversal (exploratory; needs its own pre-registration);
   - other horizons.
3. **What works without prediction:**
   - The regime work found that risk control works where direction calls fail. A 15% vol target
     cut the 40-year Nasdaq MDD from −83% to −40% (E2).
   - The group exposure map built here (narrative + exposure + sector + stock scales) can serve a
     **risk** rule instead: cap gross exposure per correlated group (for example the AI complex)
     across all modules.
   - That needs no forecast. It is a roadmap risk-control item. The paper book was at 2.3× gross
     with a 9.7% margin cushion on 11-27.
