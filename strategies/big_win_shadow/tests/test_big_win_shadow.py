import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from strategies.big_win_shadow import run as R


@pytest.mark.parametrize("now,want", [
    (datetime(2026, 12, 31, 18), ("2026-12-31", "2027-01-04")),   # New Year's Day closes the week early
    (datetime(2026, 12, 31, 12), ("2026-12-24", "2026-12-28")),   # session not finished
    (datetime(2027, 1, 6, 2), ("2026-12-31", "2027-01-04")),
    (datetime(2027, 1, 8, 22), ("2027-01-08", "2027-01-11")),
])
def test_due_decision(now, want):
    assert tuple(str(x.date()) for x in R.due_decision(now)) == want


def test_expiry_is_monthly_and_at_least_28_days_out():
    f = R._load("bw_fetch_t", "01_fetch.py")
    assert R.expiry_for(pd.Timestamp("2027-01-04"), f) == pd.Timestamp("2027-02-19")
    assert R.expiry_for(pd.Timestamp("2026-08-17"), f) == pd.Timestamp("2026-09-18")


def test_split_is_not_counted_as_a_loss():
    b = R._load("bw_build_t", "02_build.py")
    d = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    raw, adj = pd.Series([400.0, 420.0, 45.0], d), pd.Series([40.0, 42.0, 45.0], d)
    x = pd.DataFrame(dict(cp=["C"], K=[400.0], d=[d[1]], vw=[25.0]))
    z = b.outcome(x, adj, raw, 400.0, d[0], d[2])
    assert z["split"] and z["fin"] == pytest.approx(50.0) and z["maxvw"] == 25.0


def test_forward_log_is_written_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(R, "LEDGER", tmp_path)
    (tmp_path / "2026-12-31.parquet").write_bytes(b"x")
    monkeypatch.setattr(R, "score", lambda *a, **k: pytest.fail("must not rescore a logged week"))
    R.decide(datetime(2027, 1, 2, 12), 100)
    assert "already logged" in capsys.readouterr().out


def test_places_no_orders():
    src = Path(R.__file__).read_text() + (R.STUDY / "01_fetch.py").read_text()
    assert not re.search(r"submit_order|/v2/orders|/v2/account|/v2/positions|TradingClient", src)


def test_a_week_cannot_see_strikes_added_by_a_later_price():
    """v1 leak: strikes fetched for a later, higher price told earlier weeks that the stock would rise."""
    b = R._load("bw_build_t2", "02_build.py")
    now, later = b.fetch.strikes(100.0), b.fetch.strikes(125.0)
    x = pd.DataFrame([(k, cp) for k in sorted(set(now) | set(later)) for cp in "CP"], columns=["K", "cp"])
    seen = b.week_view(x, 100.0)
    assert set(seen.K) <= set(now) and len(set(later) - set(now)) > 0
    assert (seen[seen.cp == "P"].K <= 104.5).all()
