"""Level-fade shadow trader: emulates the user's discretionary QQQ level trading, research only.

No orders and no account access. Each completed session is replayed from point-in-time inputs
(archived dealer ladders, SIP minute bars, OPRA trade prints), and the decisions are written to
an append-only ledger. See README.md for the rule, the data, and how versions are refined.
"""
