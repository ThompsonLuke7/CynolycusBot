from __future__ import annotations

import json
import sys

import pandas as pd

from scripts.telegram import settle_expiry


def _idea(symbol: str, root: str, right: str, strike: float, rule: str, exit_t: str, expiry: str,
          fill_mid: float, r4_mid: float) -> dict:
    return {"symbol": symbol, "root": root, "right": right, "strike": strike, "r4_rule": rule,
            "r2_exit_t": exit_t, "expiry": expiry, "fill_mid": fill_mid, "fill_cons": fill_mid * 1.1,
            "r4_mid": r4_mid, "r4_cons": r4_mid - 0.1, "r2_mid": r4_mid}


def test_intrinsic() -> None:
    assert abs(settle_expiry.intrinsic("C", 800.0, 801.16) - 1.16) < 1e-9
    assert settle_expiry.intrinsic("P", 71.0, 70.30) == 71.0 - 70.30
    assert settle_expiry.intrinsic("C", 800.0, 790.0) == 0.0


def test_only_stock_holds_ending_on_expiry_are_settled(tmp_path, monkeypatch) -> None:
    ideas = [
        # held to expiry, stock option: settled at the official close (late $7.10 print ignored)
        _idea("MU261216C00800000", "MU", "C", 800.0, "R2", "2026-12-16T21:10:00Z", "2026-12-16", 2.0, 2.55),
        # exited on a posted close: untouched
        _idea("MU261216C00795000", "MU", "C", 795.0, "R3", "2026-12-16T21:06:00Z", "2026-12-16", 2.0, 0.5),
        # index option held to expiry: keeps its last print
        _idea("SPXW261218C07270000", "SPXW", "C", 7270.0, "R2", "2026-12-18T20:59:00Z", "2026-12-18", 3.4, 8.1),
        # R2 exit at the 15-day cap, before expiry: untouched
        _idea("NKE270115C00040000", "NKE", "C", 40.0, "R2", "2026-12-18T20:59:00Z", "2027-01-15", 0.7, -0.4),
    ]
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame(ideas).to_json(run / "ideas_scored.jsonl", orient="records", lines=True)
    closes = tmp_path / "closes.json"
    closes.write_text(json.dumps({"MU|2026-12-16": 801.0}))  # cached: no network
    monkeypatch.setattr(sys, "argv", ["settle_expiry", str(run), "--closes", str(closes)])
    settle_expiry.main()
    out = pd.read_json(run / "ideas_settled.jsonl", lines=True, convert_dates=False).set_index("symbol")
    assert out.settled.tolist() == [True, False, False, False]
    assert abs(out.loc["MU261216C00800000", "r4s_mid"] - (1.0 / 2.0 - 1)) < 1e-9
    assert abs(out.loc["MU261216C00800000", "r4s_cons"] - (1.0 / 2.2 - 1)) < 1e-9
    for sym in ["MU261216C00795000", "SPXW261218C07270000", "NKE270115C00040000"]:
        assert out.loc[sym, "r4s_mid"] == out.loc[sym, "r4_mid"]
        assert out.loc[sym, "r4s_cons"] == out.loc[sym, "r4_cons"]
