# Level-fade shadow trader

A nightly, research-only emulation of the user's discretionary QQQ level trading (first reviewed on
2026-12-04). It replays each completed session from point-in-time inputs, records every entry and exit
it would have made, and prices each one in four instruments and two exit styles. **It places no orders
and never touches an account**; a test enforces that the package references no order or account
methods.

The purpose is to test the user's method forward, then refine it one frozen version at a time. Earlier
repo studies found no average edge in fading levels:
- the 706-session QQQ range-fade test;
- the 57-session dealer pin/magnet test (`research/dealer_pin_2026-12-04`).

So treat every result here as a measurement, not an expected profit.

## The rule (levelfade@1, frozen 2026-12-07)

Bands are multiples of the prior-14-session daily ATR (A). Each band is anchored on its own level, and
levels are never chained or merged.

**Levels.** All are known at each 1-minute bar's close:
- Call wall, put wall, and the Amethyst magnets (strength-ranked |net GEX| within 3% of spot, strength
  ≥ 25%, at most 6). These come from the dealer ladder the poller archived at or before the bar's close,
  at most 5 minutes old.
- Session levels: prior-day high/low/close, and premarket high/low.

**Arming.** A touch spends a level; a touch means a bar trades within 0.02A of it. The level re-arms
after a close at least 0.10A away. So only the first touch after price has been away is tradable,
however slowly price grinds toward the level.

**Entry.** Fade an armed level at a bar's close:
- Short when price came from below, touched the level, and closed within 0.05A of it, without closing
  more than 0.02A above it. Long is the mirror image.
- If several levels fire on one side, the nearest wins. If both sides fire, no trade.
- Entries are allowed from 09:35 (in practice from the first ladder) to 15:00, only while a fresh
  ladder exists. One position at a time, at most 8 entries per session.

**Target.** The nearest level in the trade's direction, at least 0.15A beyond the entry and within 3%.
No target means no trade.

**Stop.** 0.10A past the faded level, hit when a bar trades through it.

**Exits, both scored on every entry** (a paired comparison):
- `target`: the target, the stop, or 15:45.
- `scalp`: a third of the way to the target, the stop, or 15:45. This mirrors the quick profit-taking
  seen on 12-04.

A bar that reaches both the stop and an exit counts as the stop. The position stays open until the
`target` exit, which is the style the user wants to learn to hold.

**Instruments**, one contract each, priced from OPRA trade prints:

| Arm | What |
|---|---|
| `letf_call` | the user's instrument: TQQQ call (long) / SQQQ call (short), first out-of-the-money strike, nearest expiry with prints (SQQQ lists Friday weeklies only) |
| `qqq_0dte` | QQQ same-day option, first out-of-the-money strike |
| `qqq_spread` | QQQ same-day vertical: buy the strike nearest the entry, sell the strike nearest the target |
| `qqq_next` | QQQ next-session expiry, first out-of-the-money strike (slower decay) |

**Fills and costs.**
- A fill is the first print at or after the decision time, within 180 s. Otherwise the arm records
  `no_fill`; a stale earlier print is never used.
- Costs are half the instrument's spread per leg per side plus $0.65 per contract. Half-spreads are
  QQQ $0.005, TQQQ $0.0075 and SQQQ $0.01, from the 12-04 Roll estimates.
- Raw prints are stored with every fill.

**Checks recorded per session:**
- Ladder count and first ladder time, and the bar count. The run fails fast on a partial session.
- For every priced contract, the 1-minute correlation of its price changes with QQQ's. Wrong sign or
  |corr| < 0.2 is flagged, because it means the prints are stale and not tracking value.

### Design notes (development phase, before any forward data)

- The first build used a minimum target distance of 0.05A. In June 2026 Amethyst showed magnets at
  nearly every $1 strike, so the engine scalped from one adjacent magnet to the next. The targets were
  1–2 points, the 8-trade cap was hit, and costs dominated. That is not the reviewed behavior: the
  12-04 targets were 5–6 points.
  - Raised to 0.15A (about 3 points at a $20 ATR) before the full development replay.
  - This choice was made after looking at 3 development sessions; it is recorded here for that reason.
- The first arming rule disarmed a level whenever a close came near it. That spent levels before they
  were touched on slow grinds, which is exactly the 11:56 call-wall fade on 12-04. Changed to
  touch-based arming.

## Known gaps (parity with what the user sees)

- The archive holds the poller's 0–2 DTE ladder with a 4% strike window. The Amethyst page defaults to
  the "daily/week" scope (0DTE only on Fridays) with a 50% window, so walls can differ on some days.
- The page's gamma flip (repriced zero-gamma) is not archived. The archived strike-sign-change flip
  jumps minute to minute, so v1 does not use a flip.
- The poller's first ladder arrives about 09:52–10:10 ET in winter, so the opening ~25 minutes have no
  entries. The 12-04 09:53 trade could not be taken.
- Prints, not quotes. QQQ option quotes are recorded live since 12-05 by the Schwab book recorder
  (`Data/stream_recordings/schwab/<day>/LEVELONE_OPTIONS`), which could replace print fills for the QQQ
  arms in a later version. TQQQ/SQQQ are not in that recorder.

## Running

```bash
PYTHONPATH=. .venv/bin/python -m strategies.level_fade_shadow.run --auto        # nightly (all versions)
PYTHONPATH=. .venv/bin/python -m strategies.level_fade_shadow.run --backfill 2026-06-17 2026-12-04
PYTHONPATH=. .venv/bin/python -m strategies.level_fade_shadow.run --session 2026-12-04
PYTHONPATH=. .venv/bin/python -m strategies.level_fade_shadow.run --report
```

The nightly job is a non-fatal post-stamp step of `scripts/nightly_data_readiness.sh`.

Output, under `Data/research/level_fade_shadow/`:

| Path | Contents |
|---|---|
| `forward/<version>/<session>.json` | forward evidence, written once, never rewritten |
| `dev/<version>/<session>.json` | development replay; rebuildable |
| `reports/<version>.md` | plain-language report: Works / Doesn't work / Can't tell yet, per instrument and exit style, the level-hit rate against a random-walk baseline, and the hold-vs-scalp paired difference |
| `cache/<session>/` | raw bars and prints |

The Oct–Nov 2026 sealed test window is refused.

## Refining it

1. Look at the development replay and the forward report. Write the idea down as a change to
   `config.py`.
2. Register it as a **new version**, e.g. `levelfade@2`, with `frozen_on` and `forward_from` set to the
   next session. Never edit a frozen version.
3. Every registered version runs nightly on the same sessions. Compare versions only on forward
   sessions logged after both were frozen. The development days are where ideas come from, not where
   they are proven.
4. A version is judged with the report's verdicts. "Can't tell yet" comes with the number of further
   trades needed (sized for a 15%-of-premium per-trade difference at 80% power).
