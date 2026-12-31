# Big-win book: can a model pick calls that double? (2026-12-30)

Paper research; no orders. Rules fixed first in [PREREGISTRATION.md](PREREGISTRATION.md). 133 weekly decisions, Feb 2024 to
Aug 2026, top 500 stocks by prior-month dollar volume (delisted names included), one-to-two-month calls, spreads from
recorded chains. Entry is the next session's average option price. Corrected v2 numbers; sell-at-2x payoff per trade.

| ATM calls | 2024-09 to 2025-12 | Holdout 2026-01 to 08 | Verdict |
|---|---|---|---|
| All eligible | -15.0% (n 21,055) | -16.6% (n 9,575) | Baseline |
| Cheap minus all | +1.7 pp [-1.7, +5.3] | +0.1 pp [-2.6, +3.7], MDE 4.7 | **Doesn't work alone** |
| Model top 10 minus all (primary 1) | +9.2 pp [-3.6, +22.3] | +2.3 pp [-20.6, +24.6], MDE 33 | **Can't tell yet** |
| **Book, all three checks (primary 2)** | +29.4% [-12.5, +65.4], n 26 | +9.9% [-40.3, +41.2], n 26 | **Can't tell yet; best lead** |

- Book, both periods: 29 of 52 doubled (56%, needs about 44%); +19.6% [-7.4, +45.8]; +35 pp vs all [+10.5, +61.2].
  Pooling was not pre-registered. A shuffled-label twin's book made +17% in 2024-25 and -45% in 2026, so luck this size
  happens. About 0.5 picks a week.
- OTM calls (secondary): model minus all +4.3 pp [-16.4, +25.7] on the holdout; book n 12.
- Post-hoc: on *all* eligible ATM calls, selling at 2x earned 14 pp (2024-25) and 16 pp (2026) less than holding to expiry,
  both intervals above 0. Holding averaged about 0%, half expired worthless, and the best 1% carry it.
- The user's cases inside the window: AAPL Jun 25 ranked 102, RBLX Jul 30 ranked 173. Neither was picked.

## Correction: v1 leaked the future
Option files hold every strike needed by any week of an expiry. v1 let early weeks see strikes requested because the stock
*later* moved there (put price available, call/put volume), and picked contracts knowing entry-day volume. OTM model minus all
fell from +39 to +11 pp in development and from +24 to +4 pp on the holdout. Found by the live-vs-study parity replay, fixed
in `week_view`, tested. v1 outputs are kept in `outputs/leaked_v1/`. **The holdout was therefore read twice**; no rule
or setting changed between reads. `04_artifact_checks.py` ran on v1 and did not catch this.

## Next
1. `strategies/big_win_shadow` logs picks weekly from the 2026-12-31 decision.
2. Next testable variant (new pre-registration): same setup, hold-to-expiry or a runner instead of selling at 2x, plus dated
   catalyst inputs (earnings timing, news), judged on forward weeks because 2026 is now used up.
3. Real entry quotes from Databento: about $0.14 quoted for entries, not bought.

## Sources
No external papers. Data: [Alpaca historical option bars](https://docs.alpaca.markets/us/reference/optionbars),
[Alpaca stock bars](https://docs.alpaca.markets/us/reference/stockbars), Schwab chains recorded nightly by this repo.
