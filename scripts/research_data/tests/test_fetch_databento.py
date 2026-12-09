from __future__ import annotations

from datetime import date, time

import pytest

from scripts.research_data.fetch_databento import (download_sessions, out_path, price_sessions,
                                                   resolve_contracts, session_window)


class _Meta:
    def __init__(self, sizes):
        self.sizes, self.calls = sizes, []

    def get_billable_size(self, **q):
        self.calls.append(q)
        return self.sizes[q["start"].date()]

    def get_cost(self, **q):
        return self.sizes[q["start"].date()] / 1e9 * 1.8


class _Symbology:
    def resolve(self, **q):  # mirrors the live two-step responses (continuous -> id -> raw symbol)
        if q["stype_out"] == "instrument_id":
            return {"result": {"ES.v.0": [{"d0": "2022-01-05", "d1": "2022-03-11", "s": "5782"},
                                          {"d0": "2022-03-11", "d1": "2022-06-10", "s": "3403"}]}}
        assert q["stype_in"] == "instrument_id"
        return {"result": {"3403": [{"d0": "2022-01-05", "d1": "2022-06-10", "s": "ESM2"}],
                           "5782": [{"d0": "2022-01-05", "d1": "2022-06-10", "s": "ESH2"}]}}


class _Timeseries:
    def __init__(self):
        self.fetched = []

    def get_range(self, path, **q):
        self.fetched.append(q["start"])
        with open(path, "xb") as fh:
            fh.write(b"dbn")


class _Client:
    def __init__(self, sizes):
        self.metadata, self.symbology, self.timeseries = _Meta(sizes), _Symbology(), _Timeseries()


def test_window_starts_at_utc_midnight_and_ends_at_et_close_across_dst():
    s, e = session_window(date(2022, 1, 6), time(16, 15))   # EST
    assert (s.isoformat(), e.isoformat()) == ("2022-01-06T00:00:00+00:00", "2022-01-06T21:15:00+00:00")
    s, e = session_window(date(2026, 9, 2), time(16, 15))   # EDT
    assert e.isoformat() == "2026-09-02T20:15:00+00:00"
    with pytest.raises(ValueError):
        session_window(date(2022, 1, 8), time(16, 15))      # Saturday


def test_out_path_layout(tmp_path):
    p = out_path(date(2022, 1, 6), "GLBX.MDP3", "mbo", "ES.v.0", tmp_path)
    assert p == tmp_path / "GLBX.MDP3" / "mbo" / "ES.v.0" / "2022-01-06.dbn.zst"


def test_contract_per_session_and_roll_boundary():
    got = resolve_contracts(_Client({}), "GLBX.MDP3", "ES.v.0", "continuous",
                            [date(2022, 3, 10), date(2022, 3, 11)])
    assert got == {date(2022, 3, 10): "ESH2", date(2022, 3, 11): "ESM2"}


def test_price_then_download_respects_cap_and_never_refetches(tmp_path):
    days = [date(2022, 1, 6), date(2022, 1, 12)]
    client = _Client({d: 2e9 for d in days})                 # $3.60 a session
    out_path(days[0], "GLBX.MDP3", "mbo", "ES.v.0", tmp_path).parent.mkdir(parents=True)
    out_path(days[0], "GLBX.MDP3", "mbo", "ES.v.0", tmp_path).write_bytes(b"done")
    rep = price_sessions(client, days, "GLBX.MDP3", "mbo", "ES.v.0", "continuous", time(16, 15), tmp_path)
    assert list(rep["on_disk"]) == [True, False] and rep["usd"].round(2).tolist() == [3.6, 3.6]
    with pytest.raises(RuntimeError, match="above --max-usd"):
        download_sessions(client, rep, "GLBX.MDP3", "mbo", "ES.v.0", "continuous", 3.0, tmp_path)
    assert client.timeseries.fetched == []                   # refused before any billed call
    assert download_sessions(client, rep, "GLBX.MDP3", "mbo", "ES.v.0", "continuous", 4.0, tmp_path) == 1
    assert out_path(days[0], "GLBX.MDP3", "mbo", "ES.v.0", tmp_path).read_bytes() == b"done"
    assert out_path(days[1], "GLBX.MDP3", "mbo", "ES.v.0", tmp_path).read_bytes() == b"dbn"
    assert not list(tmp_path.rglob("*.part")) and (tmp_path / "manifest.jsonl").read_text().count("\n") == 1
