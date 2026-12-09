"""X4b: "once a level breaks, stop selling that side for the day". Added 2026-12-07 ~16:40 ET AFTER seeing
X4's F1-F3 (none separated chop from trend days at entry), so it is one more exploratory variant on the same
62 sessions, not a confirmation.

Rule. A REAL touch "broke" when a later 1-minute SPY close went 0.15 ATR through its level (the study's break
line), at any time in the session; the break is known one minute after that bar starts. A spread is skipped
when an earlier touch on the SAME side (a level above broke upward, for call spreads; below broke downward, for
put spreads) had already broken before the entry minute. Same for the random-minute controls.

    PYTHONPATH=. .venv/bin/python -W ignore research/level_confluence_trades_2026-12-07/05_break_rule.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


x1 = _load("x1", "01_spy_trades.py")
x4 = _load("x4", "04_day_type.py")
ET = x1.ET


def break_times() -> pd.DataFrame:
    ev = pd.read_parquet(x1.DATA / "events_outcomes_k010.parquet")
    ev = ev[ev.set == "REAL"]
    rows = []
    for r in ev.to_dict("records"):
        bars = x4.bars_of(r["session"])
        t = pd.Timestamp(r["bar_end"], tz="UTC").tz_convert(ET)
        ratio = float(r["ratio"])
        L, s, D = float(r["L"]) / ratio, int(r["s"]), 0.15 * float(r["atr_es"]) / ratio
        after = bars[bars.index >= t]
        hit = after[(after["close"] >= L + D) if s > 0 else (after["close"] <= L - D)]
        if len(hit):
            rows.append({"session": r["session"], "s": s, "known_at": hit.index[0] + pd.Timedelta(minutes=1)})
    return pd.DataFrame(rows)


def flag(df: pd.DataFrame, brk: pd.DataFrame, side_sign: pd.Series) -> pd.Series:
    out = []
    for r, s in zip(df.itertuples(), side_sign):
        at = pd.Timestamp(f"{r.session} {r.t}", tz=ET)
        b = brk[(brk.session == r.session) & (brk.s == s) & (brk.known_at <= at)]
        out.append(len(b) > 0)
    return pd.Series(out, index=df.index)


def main() -> None:
    brk = break_times()
    sp = pd.read_parquet(x1.OUT / "x4_spreads_annotated.parquet")
    cs = pd.read_parquet(x1.OUT / "x4_controls_annotated.parquet")
    res = {}
    for label, df in (("spreads at levels", sp), ("random-minute controls", cs)):
        df = df.copy()
        df["after_break"] = flag(df, brk, df["side_sign"])
        keep, skip = df[~df.after_break], df[df.after_break]
        m_all, m_keep, m_skip = (x1.clustered(g.pnl, g.session) for g in (df, keep, skip))
        diff = x4.clustered_diff(df.pnl.to_numpy(float), (~df.after_break).to_numpy(), df.session.to_numpy())
        print(f"\n{label}:")
        for name, g, m in (("all", df, m_all), ("kept (no break yet on that side)", keep, m_keep),
                           ("skipped (that side already broke)", skip, m_skip)):
            print(f"  {name:36s} n={len(g):4d} days={g.session.nunique():2d} win {(g.pnl > 0).mean() * 100:3.0f}% "
                  f"${m[0]:+6.1f} [{m[1]:+6.1f},{m[2]:+6.1f}] total ${g.pnl.sum():+,.0f} worst {g.pnl.min():+.0f}")
        print(f"  kept - skipped: {diff[0]:+.1f} [{diff[1]:+.1f}, {diff[2]:+.1f}]")
        by_type = df.groupby(["day_type", "after_break"])["pnl"].agg(["count", "mean"]).round(1)
        print(by_type.to_string())
        res[label] = {"all": m_all, "kept": m_keep, "skipped": m_skip, "diff": diff,
                      "n_kept": int(len(keep)), "n_skipped": int(len(skip))}
    (x1.OUT / "x4b_break_rule_summary.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
