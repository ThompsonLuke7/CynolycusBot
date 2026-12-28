"""When every module must be out of an option on its expiration day.

Policy (user, 2026-12-24): we always SELL options and never exercise them, and
we sell them ourselves rather than leaving the exit to the broker.

Alpaca starts evaluating contracts that expire today at 15:30 ET. When the
account cannot pay to exercise an in-the-money long option, it sells the
position itself at market, best efforts
(https://docs.alpaca.markets/us/docs/options-trading-overview,
https://docs.alpaca.markets/us/docs/options-expiration-0-dte-faq). The paper
account has run with near-zero buying power, so that sell-out beat our old
15:40 / 15:45 cutoffs on 2026-09-18 (six calls at 15:30:49), 10-02, 10-05 and
12-18 (NTSK/S/DELL at 15:31). Those sells carry random client order ids, so no
module owns them: on 12-18, +$21,840 of realized gain reached no module ledger
and the fill certificate failed (research/daily_live_reports/
2026-12-15_to_2026-12-23.md).

15:15 leaves the 4H risk pass, which runs every ~5 minutes, about three tries
before 15:30. The option exit tries a market order first. Every caller maps this
through ``core.calendar.close_relative_time``, so on a 13:00 half-day it becomes
12:15.
"""
from __future__ import annotations

from datetime import time

EXPIRY_SELL_CUTOFF_ET = time(15, 15)
EXPIRY_SELL_CUTOFF_HHMM = EXPIRY_SELL_CUTOFF_ET.strftime("%H:%M")
