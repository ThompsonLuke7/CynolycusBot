"""Nightly stream-vs-SIP check and SIP refill (scripts/stream_recorder/sip_check.py)."""
import json

import numpy as np
import pandas as pd

from scripts.stream_recorder import sip_check
from scripts.stream_recorder.minute_bars import BARS_FILE, SCHEMA, SIP_FILL_FILE, read_bars

DAY = "2026-12-15"
ET = "America/New_York"


def _minutes(start: str, n: int) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(f"{DAY} {start}", tz=ET).tz_convert("UTC"), periods=n, freq="1min")


def _stream(symbol: str, minutes, vols, closes, complete=True) -> pd.DataFrame:
    n = len(minutes)
    return pd.DataFrame({"symbol": symbol, "minute": minutes, "open": closes, "high": closes, "low": closes,
                         "close": closes, "volume": np.asarray(vols, dtype="int64"), "trades": np.ones(n, "int32"),
                         "bid": closes, "ask": closes, "complete": complete})


def _sip(symbol: str, minutes, vols, closes) -> pd.DataFrame:
    return pd.DataFrame({"minute": minutes, "symbol": symbol, "open": closes, "high": closes, "low": closes,
                         "close": closes, "volume": np.asarray(vols, dtype="float64"),
                         "trade_count": np.ones(len(minutes))})


def _write_day(root, bars: pd.DataFrame, gaps=()):
    d = root / DAY
    d.mkdir(parents=True)
    bars.astype({"minute": "datetime64[ms, UTC]"}).to_parquet(d / BARS_FILE)
    if gaps:
        (d / "gaps.json").write_text(json.dumps({"gaps_utc": [[a.isoformat(), b.isoformat()] for a, b in gaps]}))
    return d


def test_compare_measures_volume_minutes_and_closes():
    m = _minutes("10:00", 40)
    rng = np.random.default_rng(0)
    vol = rng.integers(1_000, 50_000, 40)
    s = pd.concat([_stream("AAA", m, vol, np.full(40, 100.0)),
                   _stream("BBB", m[:20], vol[:20] // 2, np.full(20, 10.0))])
    p = pd.concat([_sip("AAA", m, vol, np.full(40, 100.01)), _sip("BBB", m, vol, np.full(40, 10.0)),
                   _sip("CCC", m, vol, np.full(40, 5.0))])
    per = sip_check.compare(s, p).set_index("symbol")
    assert per.loc["AAA", "volume_ratio"] == 1.0 and per.loc["AAA", "minute_corr"] > 0.999
    assert abs(per.loc["AAA", "close_bp_median"] - 1.0) < 0.01           # 0.01 on 100.01 = 1 bp
    assert per.loc["BBB", "stream_bars"] == 20 and per.loc["BBB", "sip_bars"] == 40
    assert per.loc["BBB", "volume_ratio"] < 0.3
    assert per.loc["CCC", "stream_bars"] == 0 and per.loc["CCC", "sip_volume"] == vol.sum()


def test_verdict_flags_volume_drift_wide_closes_and_missed_names():
    good = pd.DataFrame({"symbol": ["A", "B"], "stream_bars": [300, 300], "sip_bars": [300, 300],
                         "both_bars": [300, 300], "stream_volume": [1e6, 2e6], "sip_volume": [1e6, 2e6],
                         "minute_corr": [0.999, 0.998], "close_bp_median": [0.5, 1.0], "close_bp_p95": [3.0, 4.0],
                         "incomplete_rows": [0, 0], "volume_ratio": [1.0, 1.0]})
    assert sip_check.summarize(good, DAY, "rth", [], 7)["verdict"] == "OK"
    drift = good.assign(stream_volume=[0.8e6, 1.6e6], volume_ratio=[0.8, 0.8])
    assert "volume ratio" in sip_check.summarize(drift, DAY, "rth", [], 7)["problems"][0]
    missed = pd.concat([good, pd.DataFrame({"symbol": ["C"], "stream_bars": [0], "sip_bars": [300],
                                            "both_bars": [0], "stream_volume": [0.0], "sip_volume": [2e6],
                                            "minute_corr": [np.nan], "close_bp_median": [np.nan],
                                            "close_bp_p95": [np.nan], "incomplete_rows": [0],
                                            "volume_ratio": [0.0]})], ignore_index=True)
    sm = sip_check.summarize(missed, DAY, "rth", [], 7)
    assert sm["verdict"] == "CHECK" and sm["missed_names"] == ["C"]


def test_fill_minutes_cover_listed_gaps_and_flagged_rows():
    m = _minutes("10:00", 10)
    s = pd.concat([_stream("AAA", m[:5], [1] * 5, [1.0] * 5), _stream("AAA", m[5:6], [1], [1.0], complete=False)])
    lo, hi = sip_check.window_bounds(DAY, "rth")
    gaps = [[m[7].isoformat(), m[9].isoformat()]]
    need = sip_check.fill_minutes(s, gaps, lo, hi)
    assert m[5] in need and m[7] in need and m[8] in need                   # flagged row, listed gap
    assert not any(t in need for t in m[:5])                                 # complete stream minutes stay
    assert len(need) == 390 - 5                                              # empty minutes (not running) refill too
    dense = pd.concat([s, _stream("ZZZ", _minutes("09:30", 390), [1] * 390, [1.0] * 390)])
    assert list(sip_check.fill_minutes(dense, gaps, lo, hi)) == [m[5], m[7], m[8]]


def test_due_checks_rth_first_then_full_and_skips_finished_days(tmp_path):
    _write_day(tmp_path, _stream("AAA", _minutes("10:00", 2), [1, 1], [1.0, 1.0]))
    assert sip_check.due(tmp_path, pd.Timestamp(f"{DAY} 16:10", tz=ET).to_pydatetime(), 10) == []
    assert sip_check.due(tmp_path, pd.Timestamp(f"{DAY} 16:45", tz=ET).to_pydatetime(), 10) == [(DAY, "rth")]
    (tmp_path / "_checks").mkdir()
    (tmp_path / "_checks" / f"{DAY}.json").write_text(json.dumps({"window": "rth"}))
    assert sip_check.due(tmp_path, pd.Timestamp(f"{DAY} 18:00", tz=ET).to_pydatetime(), 10) == []
    nxt = pd.Timestamp("2026-12-16 16:45", tz=ET).to_pydatetime()
    assert sip_check.due(tmp_path, nxt, 10) == [(DAY, "full")]
    (tmp_path / "_checks" / f"{DAY}.json").write_text(json.dumps({"window": "full"}))
    assert sip_check.due(tmp_path, nxt, 10) == []


class _FakeSession:
    """Serves Alpaca v2 multi-symbol 1Min bars from a frame, two pages."""

    def __init__(self, sip: pd.DataFrame):
        self.sip, self.calls = sip, []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append(params)
        syms = params["symbols"].split(",")
        lo, hi = pd.Timestamp(params["start"]), pd.Timestamp(params["end"])
        f = self.sip[self.sip["symbol"].isin(syms) & (self.sip["minute"] >= lo) & (self.sip["minute"] <= hi)]
        half = len(f) // 2
        page = f.iloc[half:] if params.get("page_token") else f.iloc[:half]
        bars = {s: [{"t": t.isoformat().replace("+00:00", "Z"), "o": c, "h": c, "l": c, "c": c, "v": v, "n": 1,
                     "vw": c} for t, c, v in zip(g["minute"], g["close"], g["volume"])]
                for s, g in page.groupby("symbol")}

        class R:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self_inner):
                return {"bars": bars, "next_page_token": None if params.get("page_token") else "p2"}

        return R()


def test_check_day_writes_summary_per_symbol_table_and_sip_fill(tmp_path, monkeypatch):
    monkeypatch.setattr(sip_check, "PER_MINUTE", 1e9)
    m = _minutes("09:30", 390)
    vol = np.full(390, 1_000)
    stream = _stream("SPY", m, vol, np.full(390, 600.0))
    stream.loc[100, "complete"] = False                                # a reconnect minute
    gap = (m[200], m[203])                                             # three minutes the stream never saw
    stream = stream.drop(index=[200, 201, 202])
    d = _write_day(tmp_path, stream, gaps=[gap])
    sip = pd.concat([_sip("SPY", m, vol, np.full(390, 600.0)), _sip("QQQ", m, vol, np.full(390, 500.0))])
    sess = _FakeSession(sip)
    sm = sip_check.check_day(DAY, "rth", tmp_path, sess, {}, ["SPY", "QQQ"])
    assert sess.calls and all(c["feed"] == "sip" and c["adjustment"] == "raw" for c in sess.calls)
    assert sm["window"] == "rth" and sm["symbols"] == 2 and sm["incomplete_rows"] == 1
    assert sm["missed_names"] == []                                    # QQQ's 390k shares is under the 1M floor
    per = pd.read_parquet(tmp_path / "_checks" / f"{DAY}.parquet").set_index("symbol")
    assert per.loc["SPY", "stream_bars"] == 387 and per.loc["SPY", "sip_bars"] == 390
    fill = pd.read_parquet(d / SIP_FILL_FILE)
    assert sm["sip_fill_minutes"] == 4 and sorted(fill["minute"].unique()) == [m[100], m[200], m[201], m[202]]
    assert json.loads((tmp_path / "_checks" / f"{DAY}.json").read_text())["verdict"] in ("OK", "CHECK")
    filled = read_bars(d, fill=True)
    spy = filled[filled["symbol"] == "SPY"]
    assert len(spy) == 390 and spy["minute"].is_monotonic_increasing
    assert (spy.set_index("minute").loc[[m[100], m[200]], "source"] == "sip").all()
    assert (spy["source"] == "stream").sum() == 386
    plain = read_bars(d)
    assert "source" not in plain and len(plain) == 387


def test_read_bars_fill_without_a_fill_file_marks_everything_stream(tmp_path):
    d = _write_day(tmp_path, _stream("AAA", _minutes("10:00", 3), [1, 2, 3], [1.0, 1.0, 1.0]))
    f = read_bars(d, fill=True)
    assert (f["source"] == "stream").all() and len(f) == 3
    assert list(SCHEMA.names) == [c for c in f.columns if c != "source"]
