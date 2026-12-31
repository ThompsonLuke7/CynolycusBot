# Runner study: rules written before results (2026-12-30)

User's design: find the options that gained the MOST while they could still be sold, use slightly out-of-the-money
calls on hot, liquid names with a real story, recover the cost, let the rest ride, roll up and out.
Status: 2024-02..2026-08 has already been looked at twice in big_win_book, so EVERYTHING here is exploratory.
Only forward weeks can confirm. Oct-Nov 2026 stays sealed.

**Data.** Same weekly decisions, stocks (top 500 by prior-month dollar volume, delisted names included) and monthly
expiry (28-65 days) as big_win_book. Real option trades from Alpaca; daily average (VWAP) and high.
**Strikes.** By chance of finishing in the money, from the stock's own 20/60-day volatility: delta .50 .35 .20 .10.
Only strikes that week's own price asks for (`asked`), so later prices cannot leak in. Contract needs >= 50
traded on the decision day; entry = next session's VWAP, >= 10 traded.
**Label.** peak = best later daily VWAP / entry (sellable average, not one print). peak_hi uses the day's high.
A peak is a CEILING found with hindsight; it grades which setups had potential, never profit.
**Exits (all tradable, spreads charged).** x2 = sell all at 2x; hold = to expiry; trail = sell when the stock closes
under its 20-day EMA; house = sell half at 2x (cost back), rest on the trail; roll = house, and near expiry move the
remainder into the next monthly contract of the same delta while the stock is above its 50-day EMA.
**Setup groups, fixed now.**
- leader: 60-day return in top 20% of the week AND within 10% of the 52-week high AND above the 50-day EMA
- hot group: the 10 stocks that move most like it (120 days, market removed) have a mean 60-day return in the top 20%
- story: latest report (<= 100 days old) beat estimates AND (revenue up >= 20% y/y OR demand language in the press
  release: at least 2 distinct phrases of the fixed list in 02)
- start: closes above its 20-day high on >= 1.5x volume
- junk: below the 200-day average AND 60-day return in the bottom 40%
Report each alone, all four together, leader+group+story without start, junk, and everything.
**Model.** Walk-forward by month from 2024-09; target = log peak (capped 20x); inputs = big_win_book facts + group +
story; graded on the exits. Same model without group+story shows what context adds. Shuffled twin as control.
**Verdicts.** Works / Doesn't work / Can't tell yet, month-block bootstrap.
**Index.** SPY 0DTE real bid/ask: buy at ask, sell at bid; how often each delta later reaches 2x/5x/10x versus the
share needed to pay for the losers. SPX prints checked on a sample of days.

**Amendment 1 (before any payoff was computed).** SNDK's Nov 2025 release used none of the listed phrases but guided
the next quarter far above the current one. Added `guide` = midpoint of next-quarter revenue guidance / this
quarter's revenue - 1, parsed from the release. Story now = beat AND (revenue up >= 20% OR >= 2 phrases OR guide >= 8%).
This was prompted by a known winner, one more reason the result is exploratory.
**Details.** trail arms once the stock has closed above its 20-day EMA after entry and sells next session. house =
half off at 2x, rest (and the whole position before 2x) on the trail. houseH = half off at 2x, rest held to expiry.
