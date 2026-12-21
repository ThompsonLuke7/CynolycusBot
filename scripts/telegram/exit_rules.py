"""Mechanical exit rules for scored Telegram callouts, with a same-contract random-entry control.

Pre-registration: research/telegram_callouts_2026-12-19/exits_prereg.md (rules fixed before results).

Follower entry = the scorer's fill (first bar after the post minute; mid = VWAP, conservative = high).
Triggers compare bar VWAP with the mid entry, checked from the bar after the fill. Mid exit = trigger
bar VWAP; conservative exit = trigger bar low. "Flat" = last bar at or before 15:45 ET on the fill day
(if none after the fill, the last bar before 16:15 that day; if still none, the fill itself).

E0 baseline = follow-all R4 settled (r4s_*). E7/E8 combine a take-profit with E0 on the path up to E0's
exit time. Control: entries at every printed minute 09:35-15:45 ET of the fill day, same rule; E7/E8
controls share the follower's E0 exit time and price (entries after it are skipped).
"""
from __future__ import annotations

import argparse
import sys
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.telegram.score_callouts import ET, load_bars  # noqa: E402

FLAT = time(15, 45)
SAME_DAY_RULES = {"E1": ("flat",), "E2": ("tp", 0.25), "E3": ("tp", 0.50), "E4": ("tp", 1.00),
                  "E5": ("tpsl", 0.50, 0.50), "E6": ("trail", 0.50)}
RULES = ["E0", *SAME_DAY_RULES, "E7", "E8"]


def exit_index(rel: np.ndarray, rule: tuple) -> np.ndarray:
    """rel[i, j] = vwap_j / entry_i - 1 for future bars j (NaN where not a future bar).
    Returns, per row, the index of the exit bar (the last valid bar when nothing triggers)."""
    valid = ~np.isnan(rel)
    last = np.where(valid.any(1), valid.shape[1] - 1 - np.argmax(valid[:, ::-1], 1), -1)
    kind = rule[0]
    if kind == "flat":
        return last
    if kind == "tp":
        hit = valid & (rel >= rule[1])
    elif kind == "tpsl":
        hit = valid & ((rel >= rule[1]) | (rel <= -rule[2]))
    elif kind == "trail":
        peak = np.fmax.accumulate(np.where(valid, rel, -np.inf), axis=1)
        armed = peak >= rule[1]
        hit = valid & armed & (rel <= 0.5 * peak)
    else:
        raise ValueError(rule)
    first = np.argmax(hit, 1)
    return np.where(hit.any(1), first, last)


def rel_matrix(entry: np.ndarray, entry_pos: np.ndarray, vw: np.ndarray) -> np.ndarray:
    """Entries at positions entry_pos (prices entry) vs every later bar of vw."""
    rel = vw[None, :] / entry[:, None] - 1
    later = np.arange(len(vw))[None, :] > entry_pos[:, None]
    return np.where(later, rel, np.nan)


def day_path(b: pd.DataFrame, fill_t: pd.Timestamp) -> pd.DataFrame:
    """Fill bar plus later bars of the fill day up to the 15:45 flat (16:15 fallback)."""
    d = b[b.et.dt.date == fill_t.tz_convert(ET).date()]
    p = d[(d.index >= fill_t) & (d.et.dt.time <= FLAT)]
    if len(p) < 2:
        p = d[(d.index >= fill_t) & (d.et.dt.time < time(16, 15))]
    return p


def control_entries(path: pd.DataFrame, b: pd.DataFrame, day, end_t: pd.Timestamp | None = None) -> np.ndarray:
    """Positions (within path) of control entries: printed minutes 09:35-15:45 of the fill day."""
    et = path.et
    m = (et.dt.date == day) & (et.dt.time >= time(9, 35)) & (et.dt.time <= FLAT) & (path.vw.values > 0)
    if end_t is not None:
        m &= path.index < end_t
    return np.flatnonzero(m.values)


def score(idea: pd.Series, b: pd.DataFrame) -> dict:
    fill_t = pd.Timestamp(idea.fill_t)
    p_mid, p_cons = float(idea.fill_mid), float(idea.fill_cons)
    out = {"E0_mid": idea.r4s_mid, "E0_cons": idea.r4s_cons}
    day = fill_t.tz_convert(ET).date()
    # same-day mechanical rules: follower + control on the fill-day path
    path = day_path(b, fill_t)
    vw, lo = path.vw.values.astype(float), path.l.values.astype(float)
    if len(path) >= 1 and path.index[0] == fill_t:
        rel = rel_matrix(np.array([p_mid]), np.array([0]), vw)
        c_pos = control_entries(path, b, day)
        c_pos = c_pos[c_pos < len(path) - 1]
        c_rel = rel_matrix(vw[c_pos], c_pos, vw) if len(c_pos) >= 5 else None
        for name, rule in SAME_DAY_RULES.items():
            if len(path) == 1:  # nothing after the fill on its day: flat at the fill
                out[f"{name}_mid"], out[f"{name}_cons"] = 0.0, lo[0] / p_cons - 1
                continue
            j = int(exit_index(rel, rule)[0])
            out[f"{name}_mid"], out[f"{name}_cons"] = vw[j] / p_mid - 1, lo[j] / p_cons - 1
            if c_rel is not None:
                cj = exit_index(c_rel, rule)
                out[f"{name}_ctrl"] = float(np.mean(vw[cj] / vw[c_pos] - 1))
    # E7/E8: take profit before the E0 exit, else E0
    e0_t = pd.Timestamp(idea.r3_exit_t if idea.r4_rule == "R3" else idea.r2_exit_t)
    e0_mid_px = p_mid * (1 + idea.r4s_mid)
    full = b[(b.index >= fill_t) & (b.index < e0_t)]
    fvw, flo = full.vw.values.astype(float), full.l.values.astype(float)
    rel = rel_matrix(np.array([p_mid]), np.array([0]), fvw) if len(full) > 1 else None
    c_pos = control_entries(full, b, day)
    c_pos = c_pos[c_pos < len(full) - 1] if len(full) > 1 else np.array([], int)
    c_rel = rel_matrix(fvw[c_pos], c_pos, fvw) if len(c_pos) >= 5 else None
    for name, tp, share in [("E7", 0.50, 0.5), ("E8", 1.00, 1.0)]:
        row = np.nan_to_num(rel[0], nan=-np.inf) if rel is not None else np.array([-np.inf])
        hit = bool((row >= tp).any())
        if hit:
            j = int(np.argmax(row >= tp))
            tp_mid, tp_cons = fvw[j] / p_mid - 1, flo[j] / p_cons - 1
        else:
            tp_mid, tp_cons = idea.r4s_mid, idea.r4s_cons
        out[f"{name}_mid"] = share * tp_mid + (1 - share) * idea.r4s_mid
        out[f"{name}_cons"] = share * tp_cons + (1 - share) * idea.r4s_cons
        if c_rel is not None:
            ok = np.nan_to_num(c_rel, nan=-np.inf) >= tp
            any_hit = ok.any(1)
            first = np.argmax(ok, 1)
            entry = fvw[c_pos]
            tp_ret = np.where(any_hit, fvw[first] / entry - 1, e0_mid_px / entry - 1)
            out[f"{name}_ctrl"] = float(np.mean(share * tp_ret + (1 - share) * (e0_mid_px / entry - 1)))
    # E0 control = the scorer's own R4 control (same exit, random entry)
    if pd.notna(idea.r4_excess):
        out["E0_ctrl"] = float(idea.r4_mid - idea.r4_excess)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="run dir with ideas_settled.jsonl")
    ap.add_argument("--bars", type=Path, required=True, help="option_bars directory")
    a = ap.parse_args()
    s = pd.read_json(a.run / "ideas_settled.jsonl", lines=True, convert_dates=False)
    s = s[s.fill_mid.notna() & s.r4s_mid.notna()].reset_index(drop=True)
    rows = []
    for _, idea in s.iterrows():
        b = load_bars(a.bars / f"{idea.symbol}.json")
        rows.append({"idea_id": idea.idea_id, "msg_id": idea.msg_id, "symbol": idea.symbol, "day": idea.day,
                     **score(idea, b)})
    out = pd.DataFrame(rows)
    for r in RULES:
        if f"{r}_ctrl" in out:
            out[f"{r}_excess"] = out[f"{r}_mid"] - out[f"{r}_ctrl"]
    out.to_json(a.run / "exits_ideas.jsonl", orient="records", lines=True, date_format="iso")
    print(f"ideas={len(out)} -> {a.run / 'exits_ideas.jsonl'}")


if __name__ == "__main__":
    main()
