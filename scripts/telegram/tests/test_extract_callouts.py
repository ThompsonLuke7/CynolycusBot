from __future__ import annotations

from scripts.telegram.extract_callouts import extract_message


def one(text: str, when: str = "2026-10-15T14:00:00Z", fwd: str | None = None) -> dict:
    row = {"id": 1, "date_utc": when, "text": text, "edit_date_utc": None,
           "fwd_from": {"date_utc": fwd, "channel_post": 9} if fwd else None}
    recs = extract_message(row)
    assert len(recs) == 1, recs
    return recs[0]


def none(text: str) -> None:
    row = {"id": 1, "date_utc": "2026-10-15T14:00:00Z", "text": text, "fwd_from": None}
    assert extract_message(row) == []


def test_bot_open_uses_forward_time_and_fixes_ocr_strike() -> None:
    r = one("Opened 57 SPXW 780OC 08/14 @ $12.00", when="2026-08-14T15:33:00Z", fwd="2026-08-14T13:37:00Z")
    assert (r["kind"], r["root"], r["strike"], r["right"], r["expiry"], r["price"], r["qty"]) == \
        ("entry", "SPXW", 7800.0, "C", "2026-08-14", 12.0, 57)
    assert r["alert_utc"] == "2026-08-14T13:37:00Z" and r["seen_utc"] == "2026-08-14T15:33:00Z"


def test_bot_close_fields() -> None:
    r = one("Closed 100 SPXW 7740C 09/23 @ $7.60\n(Entry: $5.15) | Gain: +47.6%\nOpened: 10:53 AM ET\n"
            "Trade Summary\nTotal Closed: 100/100\nTotal Profit: $+24500.00")
    assert (r["kind"], r["price"], r["claimed_entry"], r["claimed_gain_pct"]) == ("close", 7.6, 5.15, 47.6)
    assert (r["claimed_open_time_et"], r["total_closed"], r["claimed_total_profit"]) == ("10:53 AM", "100/100", 24500.0)


def test_partial_close_with_slash_before_price() -> None:
    r = one("Partially Closed 3 SPXW 7355P 11/30 / @ $7.00 / (Entry: $2.80) | Gain: +150.0%")
    assert (r["kind"], r["partial"], r["price"], r["claimed_entry"]) == ("close", True, 7.0, 2.8)


def test_free_form_entries() -> None:
    r = one("Bto 75 spy 736p 12/1 @ 0.47 / @everyone", when="2026-12-01T15:00:00Z")
    assert (r["root"], r["strike"], r["right"], r["expiry"], r["price"], r["qty"]) == \
        ("SPY", 736.0, "P", "2026-12-01", 0.47, 75)
    r = one("SPY 771 CALL @.44 0DTE")
    assert (r["expiry"], r["price"]) == ("2026-10-15", 0.44)
    r = one("$ULS\n16 OCT 26 $70 CALL\n$1.05\n\nINSIDE BAR")
    assert (r["root"], r["strike"], r["expiry"], r["price"]) == ("ULS", 70.0, "2026-10-16", 1.05)
    r = one("$AME ⚙️\n$250 CALL | 18 SEP 26\n$0.70 PREMIUM", when="2026-09-10T14:00:00Z")
    assert (r["root"], r["strike"], r["expiry"], r["price"]) == ("AME", 250.0, "2026-09-18", 0.7)
    r = one("COST 980 PUTS 1.77 OCT 16")
    assert (r["root"], r["right"], r["expiry"], r["price"]) == ("COST", "P", "2026-10-16", 1.77)
    r = one("STAA 30 Call 11/20 at 0.25 🚨")
    assert (r["kind"], r["price"], r["expiry"]) == ("entry", 0.25, "2026-11-20")


def test_target_talk_is_not_a_result() -> None:
    r = one("🚨 IBEX 60 CALL 11/20 @ .30\n\nTHIS CAN GO 500%+")
    assert (r["kind"], r["price"]) == ("entry", 0.30)


def test_claims_and_losses() -> None:
    r = one("XSP 730p\n0.45 ➡️ 2.90 545%+ 💰🩸")
    assert (r["kind"], r["claimed_from"], r["claimed_price"], r["claimed_gain_pct"]) == ("claim", 0.45, 2.9, 545.0)
    r = one("$M 🧣\n25 SEP 2026 · $23.50 CALL\n$0.20 ➡️ $0.12 ❎\n40% LOSS! ❌", when="2026-09-20T14:00:00Z")
    assert (r["kind"], r["root"], r["expiry"], r["claimed_gain_pct"]) == ("claim", "M", "2026-09-25", -40.0)
    r = one("$1.40 on DOX here!  16% return")
    assert (r["kind"], r["root"], r["claimed_price"], r["claimed_gain_pct"]) == ("claim", "DOX", 1.4, 16.0)
    r = one("SOLD SPX 7610c @ 37.8\n\nLETS GOOOO!!! 🔥")
    assert (r["kind"], r["price"]) == ("close", 37.8)


def test_exclusions() -> None:
    none("🔍 Discovery Alert\n$META 715 Puts - 10/16\n4,364 contracts @ $1.49\n$650,672 premium")
    none("Looking @ NDX 28350c for an entry @here")
    none("Good morning VIP 🫡")
