# Big-win shadow book (bigwin@1, frozen 2026-12-30)

Logs the picks of the study in `research/big_win_book_2026-12-30` every week. **It places no orders and never reads an
account.** The study's code computes every input, so research and shadow cannot drift apart.

- Decision: after the last session of each week. Written once, with `before_entry` saying whether it was logged before
  the next open. Late rows are kept but never counted.
- Logged: every eligible name's score, for ATM and about-7%-OTM calls; `top10`, and `book` (top 50, cheap, started, max 3).
- Models were trained once on trades that expired by 2026-09-18, saved in `Data/research/big_win_book/frozen/`.
- Settling: after expiry, using the option's daily prices. Payoffs: sell at 2x, and hold to expiry.
- **Forward question, fixed now:** ATM `book` picks, sell-at-2x payoff, against all eligible ATM calls, by month. First
  read at 50 settled picks (about two years at the study's pace). Everything else is a secondary read. Weeks before the first forward decision (2026-12-31) are never added.
- Picks that do not trade 10 contracts on the entry day are logged but not graded, as in the study. Companies first listed after October 2026 are missing until `pit_universe` is refreshed.

    PYTHONPATH=. .venv/bin/python -m strategies.big_win_shadow.run --auto      # nightly: decide if due, settle if due
    PYTHONPATH=. .venv/bin/python -m strategies.big_win_shadow.run --replay 2026-08-14   # parity check, writes no ledger
    PYTHONPATH=. .venv/bin/python -m strategies.big_win_shadow.run --report

## runner@2 (`runner.py`, added 2026-12-30)
Same weekly schedule, no orders. Main group: latest report beat estimates and quarterly sales up 20%+ (`story`), 0.35-delta
monthly call. Also logs the 0.50/0.20/0.10 strikes and the hot-leader subset, which failed on 2017-2023. Needs the bars saved
by `run.py` for the same week. Log: `Data/research/big_win_runners/forward/`; graded after expiry; `--report` prints results.
A replay of 2026-08-14 matched the study on all 882 contracts and every graded return. Evidence:
[research/big_win_runners_2026-12-30](../../research/big_win_runners_2026-12-30/README.md).
