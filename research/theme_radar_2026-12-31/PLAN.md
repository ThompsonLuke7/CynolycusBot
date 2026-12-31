# Can we see a hot theme early enough? (rules written before any result, 2026-12-31)

Questions: did the narrative show up in time; does buying calls on narrative names work; which names inside a theme.

**Limits known up front.** Themes picked by hand are picked with hindsight, so part A is description only. The curated
theme list dates from June 2026. October-December 2026 is only described, never used to choose a rule.

## A. Case histories (description)
Ten named themes since 2023. For each: low, first price alarm, first month its words spread through company releases,
peak, and how much of the move was left at the alarm.

## B. Price alarm on themes
Theme index = equal-weight daily return of members trading at least $10M a day (60-day median, prior day).
Alarm: first day a theme's 60-day return is in the top 10% of themes AND it is within 2% of its 120-day high; re-arms after
60 sessions without the condition. Read: return minus SPY after 20/60/120 sessions, versus all theme-days.
Two theme lists: curated list (hindsight) and lookalike groups rebuilt from past prices only (honest). Main read = the
honest list, 60 sessions, 2017-2026-09.
Inside the theme at the alarm: strongest name, middle, weakest by 60-day return.

## C. Word radar on earnings releases (no hand-picked words)
Each month-end, latest release per company in the last 100 days. A one- or two-word term is "emerging" when at least 12
companies use it, its share of companies is at least 2.5x the share a year before, and it was not already flagged in the last 12 months.
Basket: liquid companies using the term. Main read: average return after 60 sessions minus companies of similar volatility
in the same month, all emerging terms pooled per company. Second read: only companies that also have a story (beat + sales +20%).

## D. Calls on narrative names (0.35 delta, the runner study's trades)
"Group story" = share of a stock's ten closest lookalikes (past prices) whose latest report beat with sales up 20%+.
Narrative name = own story AND group story at least 40%. Main read: narrative names minus other story names, held to
expiry, 2017-2023 real quotes. 2024-2026 shown beside it. Both periods have been read for the story rule itself, so this
is weaker evidence than that was; the comparison is new.
Also: story + emerging term (C) versus story without.

## E. Single-stock catalysts
Liquid stocks (top 1000 by dollar volume) opening 8%+ above the prior close on volume at least 3x normal for that day are NOT
usable (full-day volume is known only after the close), so: gap 8%+ at the open only. Read: open to close, 5, 20, 60 sessions,
minus SPY; report days and other days apart. And: how much of big winners' gains came overnight versus during the day.

Intervals: month-block bootstrap, 95%.

Fixed while coding, before results: C reads only the first 12,000 characters of a release (headline and management
comments; the rest is tables and legal text). B's honest groups: every quarter, 80 clusters of the 1000 most-traded stocks by
250-day correlation with the market removed, clusters of 5+ stocks kept; an alarm is dropped if half its members were in an
alarm in the last 60 sessions. All entries are at the close after the signal day.
