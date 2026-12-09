# Do stacked levels turn into profitable trades? (2026-12-07, exploratory)

Summary: buying direction at levels does not pay mechanically (X1, X2). Selling a 0DTE credit spread beyond
a touched level and holding to expiry made +$9 per spread with 89% wins on the 62 study days (X3). It beat
the same spread sold at random minutes by +$6.7 per spread [−2.8, +16.3]; the level effect is clearest below
support. This is a lead for forward testing.

X4 found that the day type decides the spread result. Chop days paid +$22 per spread with 98% wins. On trend days
the side facing the move lost −$33. None of four rules known at entry told the days apart: the range model, the
direction so far, the dealer gamma sign, and a stop after a break.

**Question (user, 12-07).** The level-fade shadow trader (`strategies/level_fade_shadow`) loses after costs on 58
archived QQQ days, yet level trading works when the user does it. Is confluence what separates the good touches
from the bad ones? The confluence layers are TA levels, options levels and ES order-book walls, as on the Level
Replay page.

**Label.** Exploratory and in-sample. X1 reuses the ES study's 62 SPY sessions: the same days and events that
produced the "TA + options + wall" lead (`research/es_book_levels_2026-12-06`). Nothing here confirms that lead.

## X1: SPY touches as trades (`01_spy_trades.py`)

**Events.** 495 real touches and 61 placebo touches at k = 0.10 ATR, grouped by the layers present at the touch.
The definitions are the study's.

**Trade.** Fade at the touch bar's close. Three exit rules:
1. A target 0.15 or 0.30 ATR from the entry, with an intrabar stop 0.10 ATR past the level.
2. The "study race": a close 0.15 ATR back counts as the target, a close 0.15 ATR through counts as the stop,
   with a 30-minute limit. These are the study's hold/break outcomes.

**Pricing.** SPY 0DTE first-out-of-the-money option from Alpaca 1-minute bars: the open of the first bar after
the decision, half a cent of spread each way and $0.65 per contract. Also priced in SPY shares with a 1-cent round
trip.

**Statistics.** Ranges are 95%, clustered by session. "Excess" is the hit rate minus the gambler's-ruin rate for
the same distances; time exits are left out of the excess.

**Study race** (the Level Replay statistic):

| Layers | Events (days) | Excess hit rate | SPY pts / ATR | 0DTE option | SPY, $ per 100 shares |
|---|---|---|---|---|---|
| TA only | 89 (34) | +1.2 [−8.3, +10.7] | −0.1% | −0.7% | +$3 [−19, +26] |
| OPT only | 28 (15) | +1.5 [−12.3, +15.4] | +0.1% | −1.4% | −$2 [−32, +27] |
| TA + OPT | 308 (55) | +4.7 [−1.2, +10.7] | +0.1% | −2.5% [−6.4, +1.4] | +$2 [−9, +14] |
| **TA + OPT + wall** | **49 (29)** | **+12.7 [+7.6, +17.7]** | **+1.6% [−0.6, +3.8]** | **−0.8% [−8.6, +6.9]** | **+$12.6 [−4, +29]** |
| Placebo price | 61 (30) | +1.2 [−6.0, +8.4] | −0.8% | −3.7% | −$9 [−36, +18] |

**Target at 0.15 / 0.30 ATR with the intrabar stop.**
- The TA + OPT + wall cell gave +6.9 and +3.6 pp of excess, with ranges spanning zero, and −1.4% / −4.2% on the
  option.
- TA + wall was positive (+8% / +35%), but on only 13 events.
- Every other cell lost on the option.

**Reading.**
- The three-layer lead reproduces as a hit rate: +12.7 pp over chance, close to the study's +12.5.
- It does **not** pay with 0DTE options. A random walk already wins about 84% of this race, because the entry
  sits on the approach side, so the target is nearer than the stop. The extra 13 pp buys about 1.6% of an ATR per
  trade, about 13 cents of SPY. The median trade lasts 13 minutes, and 31% run out the clock.
- In shares it leans positive (+$12.6 per 100 shares), but the range includes zero.
- An intrabar stop (any poke 0.10 ATR past the level) erases most of the excess. The user's wick-tolerance rule
  (judge breaks on closes) matters.

## X2: QQQ shadow trades by confluence

**Data.** The 279 development trades of `levelfade@1`, split by whether the faded level had both a TA and an
options level within 0.05 ATR. There is no order-book layer for QQQ: no NQ data was bought.

| Faded level | Trades (days) | Excess hit rate | QQQ 0DTE | QQQ next-day |
|---|---|---|---|---|
| Options only | 136 (51) | +1.7 [−7.0, +10.4] | −7.1% | −0.3% |
| TA + options | 79 (43) | +0.3 [−10.4, +11.0] | +0.6% [−14.7, +16.0] | +1.1% |
| TA only | 64 (30) | −0.5 [−10.2, +9.3] | −2.8% | −2.3% |

Two-layer confluence does not separate the trades. This matches the SPY TA + OPT row.

## X3: sell premium beyond the level (`02_spy_credit_spreads.py`, controls in `03_controls.py`)

**Why.** Price holds levels more often than chance, while bought 0DTE options lose to decay. A credit spread on
the far side of the level is paid by that decay.

**Trade.** At each touch, sell a $2-wide SPY vertical: a call spread above a level approached from below, a put
spread below a level approached from above. The short strike is the first strike at or past the study's break
line (0.15 ATR beyond the level).
- Variants: 0DTE or next-day expiry; held to expiry (0DTE) or 15:45 (next-day), bought back at a break, or
  bought back after 30 minutes.
- Costs: half a cent per leg each way plus $0.65 per contract per leg. Expiry value is the intrinsic value at
  the last 1-minute close.

**Main result** (0DTE, held to expiry; 95% ranges clustered by session):

| Trades | n (days) | Win | Avg credit | $ per spread | Return on risk |
|---|---|---|---|---|---|
| Real touches, all | 493 (61) | 89% | $0.26 | **+9.0 [+1.7, +16.4]** | +5.5% |
| TA only / OPT only | 89 / 28 | 88% / 93% | | +16.3 / +19.4 | +10% / +12% |
| TA + OPT / TA + OPT + wall | 306 / 49 | 89% / 94% | | +6.8 [−1.4, +14.9] / +12.1 [+5.8, +18.4] | +4% / +7% |
| Placebo-price touches | 61 (30) | 75% | $0.30 | −14.6 [−42, +13] | −10% |
| **Matched control**: same shape, same session, random minute away from levels | 1,039 (50) | 79% | $0.21 | **−6.8 [−18.4, +4.7]** | −3.7% |

**Other exits and expiries.**
- Buying back at the break: about −$3.
- Buying back after 30 minutes: −$1 to −$6.
- Next-day expiry: about flat.

So the decay is only collected by holding to expiry, and tail days decide the result. The worst single loss was
−$185 on a $2-wide spread.

**Is it the level or the period?** The paired real-minus-control difference per session is +$6.7
[−2.8, +16.3] (50 sessions), so it is not yet separable from the period.

| Side | At levels | At random minutes |
|---|---|---|
| Call spreads above resistance | +$15.2 | +$14.8 |
| Put spreads below support | +$2.6 | −$27.8 |

- Selling calls paid everywhere in this period, so the level adds nothing there.
- The level effect sits on the support side.
- Mornings paid: before 11:00 +$13.2, 11:00–13:00 +$10.6, after 13:00 −$0.3.
- With 2 cents per leg the total drops to +$6.2 [−1.3, +13.7].
- These are subgroups picked after looking, among about 60 cells tested today, so they are leads.

## X4: trend days vs chop days (`04_day_type.py`, `05_break_rule.py`)

**Question (user, 12-07 evening).** Spreads should win on chop days and lose on trend days, where the sold strike
sits in the move's path. Is that what happened, and can it be seen at entry?

**Day type.** Measured after the close: |close − open| / (high − low) of the session, split into thirds over the
62 days. Chop is below 0.30, trend above 0.57, 21 days each. "Into the day's move" means a call spread on a day
that closed up, or a put spread on a day that closed down.

| X3 spreads at levels, $ per spread | Trades (days) | Win | $ per spread [95%] |
|---|---|---|---|
| Chop days | 191 (21) | 98% | **+22.1 [+16.9, +27.3]** |
| Middle days | 168 (19) | 88% | +7.7 [−5.6, +20.9] |
| Trend days | 134 (21) | 79% | −7.8 [−23.0, +7.3] |
| Trend days, side away from the move | 52 (15) | 100% | +31.8 |
| Trend days, side into the move | 82 (21) | 66% | **−32.9 [−65.8, −0.1]** |
| Random minutes (controls), chop days | 421 (16) | 81% | −1.1 [−20.6, +18.5] |

- After the fact, the user's description is right.
  - On chop days, both sides pay.
  - On trend days, the side facing the move loses and the other side wins.
  - Five of the six worst sessions were trend days.
- On chop days, where the spread is sold matters: +$22 beyond levels vs −$1 at random minutes. On trend days
  the random-minute controls look like the level trades (into the move −$34, away +$29).
- Fades priced in shares show the same shape: chop +$12.2 per 100 shares [+0.7, +23.6], trend −$2.4.

**Can it be seen at entry?** Each split below was fixed before it was run, and run once.

| Known at entry | Spreads: difference [95%] | Fades: difference [95%] |
|---|---|---|
| F1: frozen intraday range model, QUIET/NORMAL minus ACTIVE/VOLATILE | +1.1 [−23.8, +26.0] | +9.3 [−23.0, +41.6] |
| F2: side away from the day's move so far, minus into it | −3.9 [−20.4, +12.5] | +0.4 [−13.4, +14.1] |
| F3: SPY dealer net GEX positive minus negative | −12.5 [−27.3, +2.2] (wrong sign) | +0.5 [−19.1, +20.1] |
| X4b, added after F1–F3: skip a side once a level on that side broke today | +4.2 [−12.8, +21.2] | — |

**Verdict: can't tell yet.** None of these four separates chop days from trend days at entry.
- F1: the range model called 82% of entries calm. On 12-07 it read ACTIVE all day, although the day's range
  was 0.46 ATR. This is its known 2026 over-forecast.
- F2: the direction so far does not predict the close. This matches E5: intraday direction is a coin flip.
- F3: the sign is opposite to the usual "positive gamma = chop" story, on both levels and random minutes
  (controls −26.6 [−52.9, −0.2]). Check the ladder sign convention before reading anything into it.
- X4b: breaks happen on chop days too (false breaks), so the rule skips good chop-day trades as well.

**Power.** With 62 days, a filter must be worth about $35 per spread to show up. A perfect chop/trend call would
be worth about $30–55, so only a strong classifier is detectable here. Anything weaker needs many more days, and
that is what the forward log is for.

## What this means

- Single levels, and TA + options together, look like chance on both symbols when the trade is to buy direction
  (X1, X2).
- **Selling premium beyond touched levels and holding to expiry is the first structure that pays on these days.**
  The part attributable to the level is clearest below support (put spreads). Across both sides it is not yet
  separable from "selling 0DTE premium paid in mid-2026".
- Re-testing on the same 62 days cannot settle it: this many variants were tried on them, so the best of them is
  partly luck.
  - Settle it on sessions from 2026-12-08 on, through a forward shadow version.
  - TA and options levels alone suffice, so no new data purchase is needed.
  - Log matched random-minute controls every day.
  - Pre-specified test: put and call spreads separately, morning entries, 0DTE to expiry, real minus matched
    control per session.
- For buying direction, the only cell above chance is the three-layer stack with a persistent ES wall. Its edge is a small, fast move:
  it suits shares or futures (or slower options), not 0DTE premium, which decays faster than the edge pays.
- **Next testable variant (confirmatory, to pre-register before any new outcome):**
  - Data: unseen sessions, either forward days with nightly ES MBO at about $1.15 a session, or the sealed
    Oct–Nov 2026 window (the user's call).
  - H1: TA + OPT + wall touches have positive excess over the random-walk race.
  - H2: they make money per share after a 1-cent round trip.
  - Sample: at 0.55 such events per session, about 90 sessions to match today's count. A per-share P&L test
    needs roughly 3× more.

## Sources

No external sources. Methods: gambler's-ruin baseline (standard result) and session-clustered standard errors
(standard). Data/API: ES study events (Databento GLBX.MDP3 MBO, Alpaca SIP, Amethyst SPY ladders); Alpaca
`/v1beta1/options/bars` for SPY 0DTE contracts (cache `Data/research/level_confluence_trades/spy_option_bars/`);
the `levelfade@1` development ledger.
