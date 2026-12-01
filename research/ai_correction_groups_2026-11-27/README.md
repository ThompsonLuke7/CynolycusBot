# Modelling the AI-trade correction group (descriptive, 2026-11-27)

The question (user): the worst losers of Oct–Nov 2026 were "the AI trade" but span sectors. Should
we model them with hand themes (hyperscalers, neoclouds, infrastructure), sectors, or something
else? And is theme/sector momentum already modelled?

Every grouping and exposure was fixed from data available **before** the 2026-10-06 QQQ peak.
- **Universe:** the 1,500 most liquid names (≥ $5, split-guarded).
- **Target:** close 10-06 → 11-20.

**Caveat:** this is one episode inside the sealed test window. It is a description; nothing was
selected on it.

## 01: which ex-ante definition explains the move (`01_which_grouping_explains.py`)

Out-of-sample cross-sectional R², 2-fold over random halves of the stocks, 50 splits:

| Grouping (as of ~10-01) | All 1,500 | 870 names v4 covers |
|---|---|---|
| Hand-curated v4 themes (75 groups, file dated 06-03) | – | 0.36 |
| Correlation sector, 2026-10 snapshot (11) | 0.44 | 0.46 |
| Dynamic theme, 09-28 (81) | 0.50 | 0.54 |
| **Betas to SPY/QQQ/SMH/IGV/XLU, May–Sep** | **0.58** | **0.62** |
| Betas + v4 themes | – | 0.62 (adds nothing) |

**The worst decile** (≤ −36%, median −46%):
- by correlation sector, 128 of 150 are "XLK" (they trade like tech);
- by v4 theme they span semis (24), semicap (14), neocloud (12), crypto (9), nuclear (6), space (5),
  copper (5), renewables, quantum, drones and power;
- their median SMH beta is 0.72, against −0.02 for the universe (multivariate beta).

**Within "AI" the damage was uneven** (v4 theme medians):

| Hit hardest | Held up |
|---|---|
| neocloud −53%, semicap −47%, semis −41% | mega-cap platforms −14%, power grid −9%, datacenter infra −8% |

The betas already carry that split.

## 02: momentum crash? early warning? (`02_momentum_and_timing.py`)

- **Prior momentum did not predict the losers.**
  - Rank correlation of Jul–Sep return with the correction return: +0.06 for stocks, +0.02 for themes.
  - By momentum quintile, Q1 −17.5% … Q5 −10.7%: a U shape, and losers kept losing.
- **Some groups topped first:** nuclear 08-25, space 08-17, crypto and neocloud 09-22.
  - At the QQQ peak, neocloud breadth was 0.36 and crypto 0.30.
  - Semis and components peaked *with* QQQ, with breadth 0.89–1.00.
  - Travel and regional banks were also well off their August peaks on 10-06 and then held up. So
    "the group already topped" is not a clean warning from this one episode.

## What this implies

1. **Model the group as an exposure, not a label.** A stock's beta to an AI/semis factor (SMH, QQQ,
   or a PCA factor), measured from past returns, captures the cross-sector "AI trade" automatically,
   and explained more of this move than any grouping. Themes stay useful to name and inspect groups
   (neocloud vs hyperscaler), but added nothing on top of the betas here.
2. **Theme momentum already exists, but only as model inputs** (Meta: 11 theme features; 30m: 9;
   built on dynamic themes that churned weekly until 11-18). Meta's ablation found them harmful as
   ranking features (−0.0167). Momentum and HTF carry no real sector information.
   - No module uses group state (trend, breadth, drawdown of the stock's group) in its order policy.
3. **History is the constraint.**
   - v4 themes were curated in June 2026, so using them before then puts hindsight into membership.
   - Dynamic themes are not point-in-time before 11-18.
   - Point-in-time history exists for return-based groups: betas, and the correlation sectors in
     `research/sector_history_2026-11-27/`.

## Next testable variant (needs pre-registration; validation 2017..2026-05-14 only)

**Group state as a module policy input.**
- Each stock gets a factor group: its dominant ex-ante beta / correlation group.
- Group state = trend, breadth and drawdown of that group's equal-weight index.
- Question: for **each module's own entries** (momentum validation OOF first; 30m after its retrain),
  does the group state change forward net return beyond the stock's own beta and momentum?
- Controls: a shuffled group-state placebo at the same trade count, plus the MDE.

## 03–05: the narrative, NBIS and banks (2026-11-29, `03_news_timeline.py`, `04_nbis_headlines.py`, `05_nbis_jpm_price.py`)

The user's read: news, social and macro context showed the AI trade breaking. Specifically:
- the midterms (Democrats win, then data-center regulation);
- the NVIDIA CEO scandal;
- NBIS failing at resistance after weeks of weak demand;
- banks disconnecting from tech.

Checked against our own data:

- **The news store caught every narrative.** The clocks below are publication time; items become
  available to the system a median 15 h later (p90 64 h).
  - Midterm headlines: 256 in the week of 11-02. A data-center moratorium appears (35 that week).
  - The Jensen Huang removal/reinstatement scandal: 241 in the week of 11-09.
  - The week of 10-12: a CoreWeave debt panic (bond yield 15%, "AI debt panic spreads") plus a
    hot CPI on 10-14.
- **Timing: the narratives came after the top.** Before 10-06, tone was positive:
  - core AI basket FinBERT net tone +0.12 (late Sep / early Oct);
  - NBIS +0.20 to +0.26, with 33–41% positive headlines.

  Tone flipped in the week of 10-12 (basket −0.15; NBIS −0.47, 64% negative) and stayed negative
  through November. News could have confirmed and extended a short over six weeks. It did not call
  the top. Specific negatives just before the peak: a Burry short and insider selling (10-05).
  Many "negative" headlines are price recaps ("stock down 4%"), which is price action restated.
- **NBIS price:**
  - Swing highs 280.8 (08-17) → 254.7 (09-08) → 255.1 (10-06): a lower high, then a failed
    retest. It then fell −67.5% to 11-20.
  - In the month before the peak NBIS was *strong* vs QQQ: +18.6% vs +5.9%, up-capture 2.3 vs
    down-capture 1.1.
  - The weak stretch was Jul–Aug (−10% vs −1.2%).
- **Banks moved first:**
  - JPM −8.5% (XLF −7.8%) while QQQ rose +5.9% from 09-04 to 10-06.
  - Afterwards JPM fell about 0.3× QQQ.
  - JPM–QQQ correlation went 0.34 → 0.54.
  - One episode; credit is already a vote in the regime.
- **Data limits:**
  - News is 1.39M of 1.42M records in 2026, and there are no availability stamps before 2026, so a
    news rule can be judged only forward.
  - No Reddit or StockTwits data exists: `signals/social_attention` was written in June and never run.
