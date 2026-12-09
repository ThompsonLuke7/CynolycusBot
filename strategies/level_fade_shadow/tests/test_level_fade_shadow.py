from __future__ import annotations

import dataclasses
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategies.level_fade_shadow import config as C
from strategies.level_fade_shadow import ledger
from strategies.level_fade_shadow.engine import run_session
from strategies.level_fade_shadow.levels import Level, minute_level_sets, rank_magnets
from strategies.level_fade_shadow.pricing import first_otm, first_print, nearest, occ, price_arm

ET = "America/New_York"
DAY = date(2026, 12, 4)            # a full session (16:00 close)
CFG = C.get("levelfade@1")
ATR = 10.0                         # touch 0.2, at-level 0.5, stop 1.0, target-min 0.5, re-arm 1.0


def bars(closes: list[float], start: str = "10:00", highs: dict | None = None, lows: dict | None = None) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp(f"{DAY} {start}", tz=ET), periods=len(closes), freq="1min")
    df = pd.DataFrame({"close": closes}, index=idx)
    df["open"] = df["close"].shift().fillna(df["close"])
    df["high"] = df[["open", "close"]].max(axis=1) + 0.05
    df["low"] = df[["open", "close"]].min(axis=1) - 0.05
    for i, v in (highs or {}).items():
        df.iloc[i, df.columns.get_loc("high")] = v
    for i, v in (lows or {}).items():
        df.iloc[i, df.columns.get_loc("low")] = v
    return df[["open", "high", "low", "close"]]


def sets(df: pd.DataFrame, levels: list[Level], fresh: bool = True) -> dict:
    return {ts: {"levels": levels, "dealer_fresh": fresh, "ladder_at": None} for ts in df.index}


LEVELS = [Level(100.0, "call_wall"), Level(97.5, "put_wall")]   # target 2.5% away (limit is 3%)


def test_slow_grind_into_level_still_trades_the_first_touch():
    # grinds from 98.6 to 99.7 (closes inside the at-level band, highs short of the touch band),
    # touches 99.9 at bar 6, then falls to the 97.5 put wall
    closes = [98.6, 98.9, 99.2, 99.5, 99.6, 99.7, 99.85, 99.3, 99.0, 98.6, 98.2, 97.8, 97.6]
    df = bars(closes, highs={6: 99.9})
    trades, diag = run_session(df, sets(df, LEVELS), ATR, CFG, DAY)
    t = trades[0]
    assert t.side == "short" and t.level == 100.0 and t.target == 97.5
    assert t.stop == pytest.approx(101.0)
    assert t.entry_bar == df.index[6]
    assert t.scalp_level == pytest.approx(99.85 - 2.35 / 3)
    assert t.exits["scalp"].reason == "scalp" and t.exits["scalp"].bar == df.index[8]     # low 98.95
    assert t.exits["target"].reason == "target" and t.exits["target"].bar == df.index[12]  # low 97.55 <= 97.7
    # the target bar is also the first touch of the armed 97.5 level from above: a reversal long
    assert len(trades) == 2 and trades[1].side == "long" and trades[1].entry_bar == df.index[12]


def test_stop_wins_a_bar_that_also_reaches_the_exit_level():
    df = bars([98.6, 99.2, 99.85, 99.5, 99.0], highs={2: 99.9, 4: 101.5})   # bar 4: through the stop and the scalp
    trades, _ = run_session(df, sets(df, LEVELS), ATR, CFG, DAY)
    t = trades[0]
    assert t.exits["scalp"].reason == "stop" and t.exits["target"].reason == "stop"
    assert t.exits["target"].bar == df.index[4]


def test_level_rearms_only_after_moving_away():
    # trade at bar 2 (stopped at bar 3); touches at bars 4-6 without leaving -> nothing;
    # bar 7 closes 1.5 away (re-arms), bar 9 touches again -> second trade
    closes = [98.6, 99.2, 99.85, 101.5, 99.6, 99.85, 99.3, 98.5, 98.9, 99.85, 99.0]
    df = bars(closes, highs={2: 99.9, 5: 99.9, 9: 99.9})
    trades, _ = run_session(df, sets(df, LEVELS), ATR, CFG, DAY)
    assert [t.entry_bar for t in trades] == [df.index[2], df.index[9]]


def test_no_entries_without_a_fresh_dealer_ladder():
    df = bars([98.6, 99.2, 99.85, 99.0], highs={2: 99.9})
    trades, diag = run_session(df, sets(df, LEVELS, fresh=False), ATR, CFG, DAY)
    assert trades == [] and diag["dealer_fresh_bars"] == 0


def test_both_sides_firing_is_skipped():
    lv = [Level(100.0, "call_wall"), Level(100.6, "magnet"), Level(98.0, "put_wall"), Level(102.5, "PDH")]
    # sits at 100.3 between the two levels without touching either, then one bar touches both
    df = bars([100.3, 100.3, 100.25], highs={2: 100.45}, lows={2: 100.15})
    trades, diag = run_session(df, sets(df, lv), ATR, CFG, DAY)
    assert trades == [] and diag["signals_conflict"] == 1


def test_entry_cutoff_and_data_end():
    closes = [98.6, 99.2, 99.85] + [99.3] * 6
    df = bars(closes, start="15:38", highs={2: 99.9})
    trades, _ = run_session(df, sets(df, LEVELS), ATR, CFG, DAY)
    assert trades == []                       # 15:40 is after the 15:00 entry cutoff
    df = bars(closes, start="14:55", highs={2: 99.9})
    trades, _ = run_session(df, sets(df, LEVELS), ATR, CFG, DAY)
    assert trades and trades[0].exits["target"].reason == "data_end"


def test_no_target_no_trade():
    df = bars([98.6, 99.2, 99.85, 99.0], highs={2: 99.9})
    trades, diag = run_session(df, sets(df, [Level(100.0, "call_wall")]), ATR, CFG, DAY)
    assert trades == [] and diag["skipped_no_target"] == 1


def test_minute_level_sets_use_the_ladder_known_at_the_close(tmp_path: Path):
    lad = pd.DataFrame({"strike": [98.0, 100.0, 102.0], "spot": 100.0, "call_gex": [1.0, 5.0, 9.0],
                        "put_gex": [-9.0, -5.0, -1.0], "net_gex": [-8.0, 0.0, 8.0], "abs_net_gex": [8.0, 0.0, 8.0],
                        "total_vex": [1.0, 1.0, 1.0]})
    p = tmp_path / "l.csv"
    lad.to_csv(p, index=False)
    idx = pd.date_range(pd.Timestamp(f"{DAY} 10:00", tz=ET), periods=8, freq="1min")
    written = datetime(2026, 12, 4, 15, 1, 30, tzinfo=timezone.utc)     # 10:01:30 ET
    out = minute_level_sets(idx, [(written, p)], [Level(90.0, "PDL")], CFG)
    assert not out[idx[0]]["dealer_fresh"]             # bar 10:00-10:01 closes before the ladder was written
    assert out[idx[1]]["dealer_fresh"]                 # 10:01-10:02 closes after it
    assert out[idx[5]]["dealer_fresh"] and not out[idx[6]]["dealer_fresh"]   # 270 s fresh, 330 s too old
    assert {lv.source for lv in out[idx[1]]["levels"]} >= {"call_wall", "put_wall", "PDL"}


def test_magnet_ranking_matches_amethyst():
    from UI.amethyst_dashboard import _rank_levels
    rng = np.random.default_rng(7)
    strikes = np.arange(640.0, 681.0, 1.0)
    lad = pd.DataFrame({"strike": strikes, "net_gex": rng.normal(0, 1e6, len(strikes))})
    lad.loc[lad.strike == 660.0, "net_gex"] = 5e6
    spot = 658.3
    ours = rank_magnets(lad, spot, CFG)
    grid = _rank_levels({"levels": {"spot": spot}, "rows": lad.to_dict("records")})
    theirs = [(m["strike"], m["strength"]) for m in grid["levels"]["magnets"]]
    assert [k for k, _ in ours] == [k for k, _ in theirs]
    assert np.allclose([s for _, s in ours], [s for _, s in theirs])


def test_contract_helpers():
    assert first_otm(43.72, "C", 0.5) == 44.0
    assert first_otm(44.0, "C", 0.5) == 44.5               # at the strike -> next one up
    assert first_otm(660.11, "P", 1.0) == 660.0
    assert first_otm(660.0, "P", 1.0) == 659.0
    assert nearest(655.6, 1.0) == 656.0
    assert occ("SQQQ", DAY, "C", 44.5) == "SQQQ261204C00044500"


def test_first_print_never_looks_back_and_respects_the_wait():
    p = pd.DataFrame({"ts": pd.to_datetime(["2026-12-04 15:00:10", "2026-12-04 15:05:00"], utc=True),
                      "price": [1.0, 2.0]})
    at = pd.Timestamp("2026-12-04 10:00:30", tz=ET)
    assert first_print(p, at, 180) is None                  # 10:00:10 is before; 10:05 is too late
    assert first_print(p, at, 600)[0] == 2.0


def test_spread_pricing_arithmetic():
    from strategies.level_fade_shadow.engine import Exit, Trade
    t = Trade(session=DAY, rule_version="levelfade@1", entry_bar=pd.Timestamp(f"{DAY} 11:55", tz=ET), side="short",
              entry_qqq=660.0, level=660.0, level_sources=["call_wall"], target=655.0, target_sources=["magnet"],
              stop=662.0, scalp_level=658.3, atr=20.0, touch_band=0.4, ladder_at=None)
    t.exits = {"target": Exit(pd.Timestamp(f"{DAY} 12:40", tz=ET), "target", 655.0),
               "scalp": Exit(pd.Timestamp(f"{DAY} 12:10", tz=ET), "scalp", 658.3)}

    class Store:
        data = {"QQQ261204P00660000": [("16:56:05", 1.84), ("17:11:00", 2.50), ("17:41:00", 4.50)],
                "QQQ261204P00655000": [("16:56:20", 0.49), ("17:11:00", 0.60), ("17:41:00", 1.20)]}

        def get(self, sym):
            rows = self.data[sym]
            return pd.DataFrame({"ts": pd.to_datetime([f"2026-12-04 {h}" for h, _ in rows], utc=True),
                                 "price": [px for _, px in rows]})

    legs = [("QQQ261204P00660000", +1), ("QQQ261204P00655000", -1)]
    out = price_arm(legs, t, Store(), CFG)
    assert out["entry_debit"] == pytest.approx((1.84 + 0.005) - (0.49 - 0.005))
    tgt = out["exits"]["target"]
    credit = (4.50 - 0.005) - (1.20 + 0.005)
    assert tgt["exit_credit"] == pytest.approx(credit)
    cost = out["entry_debit"] * 100 + 2 * 0.65
    assert tgt["pnl_usd"] == pytest.approx(credit * 100 - 2 * 0.65 - cost)


def test_ledger_forward_is_write_once_and_sealed_is_refused(tmp_path: Path):
    cfg = dataclasses.replace(CFG, forward_from=date(2026, 12, 7))
    ledger.write(date(2026, 12, 8), cfg, {"x": 1}, root=tmp_path)
    with pytest.raises(FileExistsError):
        ledger.write(date(2026, 12, 8), cfg, {"x": 2}, root=tmp_path)
    ledger.write(date(2026, 12, 4), cfg, {"x": 1}, root=tmp_path)       # development: rebuildable
    ledger.write(date(2026, 12, 4), cfg, {"x": 2}, root=tmp_path)
    with pytest.raises(ValueError):
        ledger.write(date(2026, 10, 15), cfg, {"x": 1}, root=tmp_path)


def test_package_never_touches_orders_or_accounts():
    src = "".join(p.read_text() for p in Path(__file__).resolve().parents[1].glob("*.py"))
    for banned in ("submit_", "cancel_order", "replace_order", "get_account", "get_positions", "get_orders"):
        assert banned not in src, banned


def test_verdicts_cluster_by_session_and_use_plain_words():
    from strategies.level_fade_shadow.report import verdict
    rng = np.random.default_rng(1)
    few = pd.Series(rng.normal(0.3, 0.2, 30))
    days_few = pd.Series(np.repeat(np.arange(5), 6))
    assert verdict(few, days_few, 0.15).startswith("Can't tell yet")          # 5 days < 10
    days = pd.Series(np.repeat(np.arange(30), 4))
    assert verdict(pd.Series(rng.normal(0.30, 0.2, 120)), days, 0.15).startswith("Works so far")
    assert verdict(pd.Series(rng.normal(-0.30, 0.2, 120)), days, 0.15).startswith("Doesn't work")
    assert verdict(pd.Series(rng.normal(0.0, 0.05, 120)), days, 0.15).startswith("Too small to matter")
    wide = verdict(pd.Series(rng.normal(0.05, 1.5, 120)), days, 0.15)
    assert wide.startswith("Can't tell yet") and "more trades" in wide
    # identical trades within a day are one observation, not four: clustering must widen the range
    same_day = pd.Series(np.repeat(rng.normal(0.1, 0.5, 30), 4))
    assert "Can't tell yet" in verdict(same_day, days, 0.15) or "Too small" in verdict(same_day, days, 0.15)


def test_auto_keeps_going_after_a_failed_session(monkeypatch, tmp_path: Path):
    from strategies.level_fade_shadow import run as R
    cfg = dataclasses.replace(CFG, forward_from=date(2026, 12, 7))
    monkeypatch.setattr(C, "VERSIONS", {cfg.version: cfg})
    monkeypatch.setattr(R.ledger, "exists", lambda d, c: False)
    written = []
    monkeypatch.setattr(R.ledger, "write", lambda d, c, rec: written.append(d))

    def fake_run_one(d, c, now=None):
        if d == date(2026, 12, 7):
            raise RuntimeError("alpaca outage")
        return {"status": "ok", "trades": []}
    monkeypatch.setattr(R, "run_one", fake_run_one)
    out = R.run_auto(now=datetime(2026, 12, 9, 22, 0, tzinfo=timezone.utc))
    assert any("2026-12-07 ERROR" in line for line in out)
    assert written == [date(2026, 12, 8), date(2026, 12, 9)]      # later sessions still logged
