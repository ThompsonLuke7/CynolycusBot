# Can we catch the big winners? (2026-12-29/30)

Research only; no live change. Scripts 01-06; rules for T1-T3 fixed first in [PREREG_cheap_moves.md](PREREG_cheap_moves.md).
Script 06 is post-hoc. Data: `Data/research/tail_capture_20261229/`.

| Question | Verdict | Result |
|---|---|---|
| Would looser exits have caught our option winners? (01, 02; exploratory, includes Oct-Nov 2026) | No, for the rules tried | 35% of 997 positions touched 2x by expiry, 2.3% closed there. Actual -13%; sell at 2x -21%; hold -31% |
| T1: SPY 0DTE straddles when our move forecast says cheap (03) | Doesn't work | 752 sessions, 10:00: cheap -8.3% [-17.4, +1.2], other -8.3%, difference +0.1 pp [-11, +12], MDE 17 pp. Straddle price ranks the move better than our forecast (0.31 vs 0.27) |
| T2: single-stock calls, cheap minus expensive vs realised vol (04) | Can't tell yet | +20.5 pp [-2, +44], MDE 33 pp. Secondary straddles +10.7 pp [+1.8, +20.7], but month blocks give [-3, +24] (06) |
| T3: entry-time facts vs reaching 2x on our own trades (05) | Doesn't separate with these 13 facts | Swing AUC 0.45 [0.36, 0.53], n 269; intraday 0.55 [0.49, 0.60], n 722; 56 days each |

T2 limits: tickers were cached because our modules picked them, so return levels are not usable; prices are trade prints;
cost is assumed at 5% of premium (at 10% the cheap third's straddle gain is gone); 14 expiry months; top 1% of calls
make 38% of call profit. T1 spot is from put-call parity; moves are taken as percentages of dividend-adjusted bars.
T3 uses price-only facts, not model features.

**Update 2026-12-30: T2b was run on a fair stock list and the cheap-option lead did not hold ([big-win book](../big_win_book_2026-12-30/README.md)).**

**Next variant (T2b):** a point-in-time list of liquid optionable names, every month from 2024-02, chosen without our
modules; primary = straddle and call, cheap minus expensive, month blocks. Needs roughly 3x this many months.

## Sources
- Goyal and Saretto, "Cross-section of option returns and volatility", Journal of Financial Economics 94(2), 2009:
  [abstract](https://ideas.repec.org/a/eee/jfinec/v94y2009i2p310-326.html). Abstract only.
- 0DTE SPX variance risk premium working paper, SSRN 4641356. Search summary only; title and authors not verified.
- Data: Databento OPRA cbbo-1m; [Alpaca option bars](https://docs.alpaca.markets/us/reference/optionbars).
