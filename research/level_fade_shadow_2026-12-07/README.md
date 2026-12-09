# Level-fade shadow trader: build and development replay (2026-12-07)

**Question (user, 12-07).** Build a shadow trader that emulates the user's 12-04 QQQ level trading every day, so the
method can be refined over time. The method is: fade Amethyst levels, using TQQQ/SQQQ options.

**Built.** `strategies/level_fade_shadow/`; its README is the frozen rule spec for `levelfade@1`.
- Nightly, research only, no orders.
- Each trade is priced in four instruments:
  - the user's TQQQ/SQQQ first-out-of-the-money call;
  - a QQQ 0DTE option;
  - a QQQ level-to-level vertical spread;
  - a QQQ next-day-expiry option.
- Each trade is scored with two exit styles: hold to the next level, or scalp a third of the way.
- Forward evidence starts 2026-12-07 and is written once per session.

## Development replay (in-sample; the rule was designed on these days)

**Sample.** 2026-06-17..09-30 and 12-01..12-04: 77 sessions, of which 58 have archived QQQ ladders. Oct–Nov was
not replayed. 279 trades.

**Costs and statistics.** Half-spread plus $0.65 per contract. Ranges are clustered by session.

**Data checks.**
- 2 of 951 priced contracts were flagged by the tracking check.
- No fill within 180 s: about 6% of TQQQ/SQQQ trades and 1–3% of QQQ trades.

| Result | Verdict |
|---|---|
| Hold to the target | −4.1% TQQQ/SQQQ, −4.0% QQQ 0DTE, −5.0% spread, −0.4% next-day: too small to matter (each range rules out +15%) |
| Quick scalp | Doesn't work: −8.6% TQQQ/SQQQ, −6.2% 0DTE, −7.0% spread; next-day −1.6% |
| Levels vs chance | Target reached 35% vs 34% random walk (+0.8 pp, range −5 to +7): too small to matter |
| Hold vs scalp, same entries | +4.7% per trade on TQQQ/SQQQ (range +0.4 to +9.0); +1–2% on the QQQ arms |
| Splits (descriptive) | Magnets 39% reached vs 34%; walls 19% vs 35% (QQQ 0DTE −18%); afternoon worst |

On 12-04 itself the engine took 3 trades. On the QQQ 0DTE option with the target exit they returned:
- +64%: long at 655, held to 660;
- +140%: short at the 660 call wall, held to 655;
- −80%: long at 655, stopped at 652.9.

The method can win on a day like 12-04 and still lose on average across days. The follow-up confluence study
is `research/level_confluence_trades_2026-12-07/`.

## Data

- Archived QQQ dealer ladders.
- Alpaca SIP bars (QQQ, TQQQ, SQQQ).
- Alpaca `/v1beta1/options/trades`.
- Ledger `Data/research/level_fade_shadow/dev/levelfade_v1/`; report `Data/research/level_fade_shadow/reports/levelfade_v1.md`.

## Sources

- Roll (1984), *A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market*, Journal of
  Finance 39(4), [DOI 10.1111/j.1540-6261.1984.tb03897.x](https://doi.org/10.1111/j.1540-6261.1984.tb03897.x).
  Used for the half-spread assumptions. The DOI is given from memory and was not re-checked.
- The gambler's-ruin baseline is a standard result.
- Data/API: Alpaca Market Data (SIP bars, OPRA trades); internal gamma-ladder archive.
