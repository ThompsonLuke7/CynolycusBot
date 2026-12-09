"""Level replay: one session of the ES book-levels study, bar by bar, exactly as the study counted it.

Data assembly for ``UI/level_replay_dashboard.py``. The source of truth is the frozen study in
``research/es_book_levels_2026-12-06`` (outcomes computed once, 2026-12-06):

  * levels come from that study's own ``levels_at`` (imported, not re-implemented);
  * measures, context and outcomes come from its frozen ``events_outcomes_k*.parquet``;
  * the touch loop is re-run here with tracing (arming state per level, and why a reach of a band was NOT
    counted). The traced loop must reproduce the frozen events, and each outcome is re-raced to find the bar
    that settled it. Both checks are reported in the payload (``parity``), never hidden.

Read-only, except the reviewer's own flags, which are appended to
``Data/research/es_book_levels/review_flags.jsonl`` (one JSON object per line, never rewritten).
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import threading
from collections import OrderedDict
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STUDY_DIR = REPO / "research" / "es_book_levels_2026-12-06"
DATA = REPO / "Data" / "research" / "es_book_levels"
FLAGS_PATH = DATA / "review_flags.jsonl"
ET = ZoneInfo("America/New_York")
NS_MIN = 60_000_000_000
TICK = 0.25
HORIZON = 30                      # bars, as in 07_tests.py
KS = (0.10, 0.05, 0.20)          # 0.10 is the registered band; the others are the registered sensitivities
ETF_ORDER = ["SPY", "QQQ", "IWM", "DIA", "SMH", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB",
             "XLC", "XLRE", "VIXY"]
FLAG_KINDS = ("missed_touch", "extra_touch", "missing_level", "wrong_level", "agree", "disagree", "other")
MAX_CACHED = 3

_lock = threading.Lock()
_cache: "OrderedDict[tuple[str, float], dict]" = OrderedDict()


# ---------------------------------------------------------------------------------------------------- study code
@lru_cache(maxsize=1)
def _study():
    """The study's 06_events.py as a module (its file name is not importable)."""
    name = "es_book_levels_06_events"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, STUDY_DIR / "06_events.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def _inputs() -> dict:
    """Session-independent inputs, loaded once: SPY daily levels/ATR, VIX, regime votes, calibration cuts."""
    e = _study()
    er_cut, ag_cut = e.calibration_cuts()
    vix_close = pd.read_parquet(e.VIX_PATH)["close"].dropna()
    vix_close.index = pd.to_datetime(vix_close.index).date
    from signals.market_regime.regime_vote import VOTE_RULES
    return {"daily": e.spy_daily(), "vix_pct": e.vix_pct(), "vix_close": vix_close, "regime": e.regime_votes(),
            "er_cut": er_cut, "ag_cut": ag_cut, "n_votes": len(VOTE_RULES)}


def _kkey(k: float) -> str:
    return f"{int(round(k * 100)):03d}"


@lru_cache(maxsize=len(KS))
def frozen_events(k: float) -> pd.DataFrame:
    path = DATA / f"events_outcomes_k{_kkey(k)}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"frozen study output missing: {path}")
    return pd.read_parquet(path)


def listed_days() -> list[str]:
    return (STUDY_DIR / "level_days.txt").read_text().split()


def parse_k(raw: str | None) -> float:
    k = float(raw) if raw not in (None, "") else 0.10
    for known in KS:
        if abs(k - known) < 1e-9:
            return known
    raise ValueError(f"k must be one of {KS}")


# ---------------------------------------------------------------------------------------------------- day picker
def days() -> dict:
    """Every study session with its event counts (counts use outcomes, so they are hindsight about the whole day)."""
    ev = frozen_events(0.10)
    real = ev[ev["set"] == "REAL"]
    out = []
    for d in listed_days():
        g = real[real["session"] == d]
        out.append({
            "day": d, "weekday": date.fromisoformat(d).strftime("%a"),
            "available": (DATA / "es_sessions" / d / "bars.parquet").exists(),
            "events": int(len(g)), "triple": int((g["layers"] == 3).sum()), "walls": int(g["wall"].sum()),
            "hold": int((g["outcome"] == "HOLD").sum()), "break": int((g["outcome"] == "BREAK").sum()),
            "timeout": int((g["outcome"] == "TIMEOUT").sum()),
            "vix_pct": _f(g["vix_pct"].iloc[0]) if len(g) else None,
            "regime_votes": _f(g["regime_votes"].iloc[0]) if len(g) else None,
        })
    return {"days": out, "ks": list(KS), "study": STUDY_DIR.name}


# ---------------------------------------------------------------------------------------------------- session payload
def session(day: str, k: float) -> dict:
    if day not in listed_days():
        raise ValueError(f"{day} is not a study session")
    key = (day, k)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    payload = _build(day, k)
    with _lock:
        _cache[key] = payload
        while len(_cache) > MAX_CACHED:
            _cache.popitem(last=False)
    return payload


def cached_sessions() -> list[str]:
    with _lock:
        return [f"{d}@{k}" for d, k in _cache]


def _build(day: str, k: float) -> dict:
    e = _study()
    inp = _inputs()
    d = date.fromisoformat(day)
    s = e.load_session(d, inp["daily"], inp["vix_pct"], inp["regime"])
    ends = s.bars.index.to_numpy(dtype="int64")
    idx = {int(x): i for i, x in enumerate(ends)}
    ratio = s.ratio.reindex(ends)

    real = _trace(e, s, k, placebo=False, idx=idx)
    plc = _trace(e, s, k, placebo=True, idx=idx)
    frozen = frozen_events(k)
    frozen = frozen[frozen["session"] == day]
    events, outcome_mismatch = _events(e, s, frozen, idx)
    parity = {
        "REAL": _parity(e, real["found"], frozen[frozen["set"] == "REAL"]),
        "PLACEBO": _parity(e, plc["found"], frozen[frozen["set"] == "PLACEBO"]),
        "outcomes_checked": len(events), "outcome_mismatches": outcome_mismatch,
        "gap_through": {"REAL": real["gaps"], "PLACEBO": plc["gaps"]},
    }
    parity["ok"] = (parity["REAL"]["ok"] and parity["PLACEBO"]["ok"] and not outcome_mismatch)

    atr_es = [s.atr * r if np.isfinite(r) else None for r in ratio.to_numpy()]
    vix_close, vix_day = e.prior(inp["vix_close"], d)
    return _clean({
        "day": day, "k": k, "contract": s.info.get("contract"),
        "rules": {"band_b": f"{k:.2f} x ATR_es", "arm": "2.5 x b", "outcome_D": f"max(0.15, {1.5 * k:.3f}) x ATR_es",
                  "D_mult": max(0.15, 1.5 * k), "first_decision": "10:01", "last_decision": "15:30",
                  "horizon_bars": HORIZON, "max_touches": 3},
        "bars": [{"t": int((x - NS_MIN) // 1_000_000_000), "end": int(x // 1_000_000_000),
                  "o": r.open, "h": r.high, "l": r.low, "c": r.close, "v": int(r.volume), "nt": bool(r.no_trade)}
                 for x, r in zip(ends, s.bars.itertuples(index=False))],
        "ratio": list(ratio.to_numpy()), "atr_es": atr_es,
        "daily": {"spy_atr14": s.atr, "spy_open": s.spy_open, **{f"spy_{kk}": v for kk, v in s.pd_levels.items()},
                  "es_onh": s.info.get("onh"), "es_onl": s.info.get("onl"),
                  "vix_prior_close": vix_close, "vix_prior_date": vix_day, "vix_pct": s.vix_pct,
                  "regime_votes": s.regime, "n_votes": inp["n_votes"]},
        "context": _context(e, s, d, ends, inp),
        "book": _book(s, ends),
        "tracks": {"REAL": real["tracks"], "PLACEBO": plc["tracks"]},
        "misses": real["misses"] + plc["misses"],
        "events": events,
        "parity": parity,
        "snapshots": [int(t // 1_000_000_000) for t in s.snaps["ts"]] if len(s.snaps) else [],
    })


def _trace(e, s, k: float, *, placebo: bool, idx: dict) -> dict:
    """06_events.touches() with tracing. The counting logic below is a line-for-line copy and is checked against
    the frozen events by _parity(); the tracing only records state, it never changes a decision."""
    state: dict = {}
    found, misses, gaps = [], [], 0
    tracks: dict[str, dict] = {}
    last_miss: dict[str, tuple[int, str]] = {}
    first_decision, last_decision = e.ns(s.day, 10, 1), e.ns(s.day, 15, 30)
    loop_start = e.ns(s.day, 9, 31)
    for E in s.bars.index:
        if E not in s.ratio.index:
            continue
        i = idx[int(E)]
        in_loop = loop_start <= E <= last_decision
        atr_es = s.atr * s.ratio[E]
        b, a = k * atr_es, 2.5 * k * atr_es
        bar = s.bars.loc[E]
        for layer, ident, typ, L, order in e.levels_at(s, E, placebo):
            key = str(ident)
            tr = tracks.setdefault(key, {"layer": layer, "pts": []})
            if not in_loop:
                tr["pts"].append([i, round(float(L), 4), -1, 0, 0, typ])
                continue
            st = state.setdefault(ident, {"armed": False, "s": 0, "n": 0})
            touched = False
            reason = None
            if st["armed"] and E >= first_decision and st["n"] < 3:
                reach = bar.high >= L - b if st["s"] > 0 else bar.low <= L + b
                if reach:
                    touched, st["armed"] = True, False
                    far = bar.close > L + b if st["s"] > 0 else bar.close < L - b
                    if far:
                        gaps += 1
                        reason = "gap"
                    else:
                        st["n"] += 1
                        ext = bar.high if st["s"] > 0 else bar.low
                        dist = max(0.0, L - ext) if st["s"] > 0 else max(0.0, ext - L)
                        found.append({"bar_end": int(E), "s": st["s"], "layer": layer, "ident": str(ident), "type": typ,
                                      "L": float(L), "dist": dist, "order": order, "b": b, "atr_es": atr_es,
                                      "ratio": float(s.ratio[E])})
            elif st["armed"]:                                   # tracing only: armed, but not allowed to count
                reach = bar.high >= L - b if st["s"] > 0 else bar.low <= L + b
                if reach:
                    reason = "early" if E < first_decision else "cap"
            elif bar.high >= L - b and bar.low <= L + b:        # tracing only: inside the band while not armed
                reason = "unarmed_open" if st["n"] == 0 and st["s"] == 0 else "unarmed"
            side_before = st["s"]
            if not st["armed"] and not touched and abs(bar.close - L) >= a:
                st["armed"], st["s"] = True, (1 if bar.close < L else -1)
            tr["pts"].append([i, round(float(L), 4), int(st["armed"]), int(st["s"]), int(st["n"]), typ])
            if reason is not None:
                prev = last_miss.get(key)
                if reason == "gap" or prev is None or prev != (i - 1, reason):
                    misses.append({"i": i, "set": "PLACEBO" if placebo else "REAL", "ident": key, "layer": layer,
                                   "type": typ, "L": float(L), "b": b, "side": side_before, "reason": reason,
                                   "n": st["n"]})
                last_miss[key] = (i, reason)
    for tr in tracks.values():
        tr["label"] = _label(tr["layer"], tr["pts"][-1][5] if tr["pts"] else "")
    return {"found": found, "gaps": gaps, "misses": misses,
            "tracks": [{"ident": kk, **v} for kk, v in tracks.items()]}


def _label(layer: str, typ: str) -> str:
    return typ.replace("PLACEBO_", "P·") if layer == "PLACEBO" else typ


def _parity(e, found: list[dict], frozen: pd.DataFrame) -> dict:
    traced = {(int(ev["bar_end"]), ev["ident"], int(ev["s"])) for ev in e.group_events(found)}
    stored = {(int(r.bar_end), r.ident, int(r.s)) for r in frozen.itertuples(index=False)}
    return {"traced": len(traced), "frozen": len(stored), "ok": traced == stored,
            "frozen_only": sorted(map(list, stored - traced))[:20], "traced_only": sorted(map(list, traced - stored))[:20]}


def race_at(closes: np.ndarray, L: float, s: int, D: float) -> tuple[str, int | None]:
    """07_tests.race() that also returns the position of the settling close."""
    for j, c in enumerate(closes):
        if (s > 0 and c <= L - D) or (s < 0 and c >= L + D):
            return "HOLD", j
        if (s > 0 and c >= L + D) or (s < 0 and c <= L - D):
            return "BREAK", j
    return "TIMEOUT", None


def _events(e, s, frozen: pd.DataFrame, idx: dict) -> tuple[list[dict], int]:
    closes = s.bars["close"]
    ends = s.bars.index.to_numpy(dtype="int64")
    out, mismatch = [], 0
    for r in frozen.sort_values(["bar_end", "set"]).itertuples(index=False):
        i = idx[int(r.bar_end)]
        after = (ends > r.bar_end) & (ends <= r.bar_end + HORIZON * NS_MIN)
        D = max(0.15, 1.5 * r.k) * r.atr_es
        outcome, j = race_at(closes.to_numpy()[after], r.L, r.s, D)
        pos = np.flatnonzero(after)
        res_i = int(pos[j]) if j is not None else (int(pos[-1]) if len(pos) else i)
        if outcome != r.outcome:
            mismatch += 1
        m0 = float(closes.iloc[i])
        to_hold = m0 - (r.L - D) if r.s > 0 else (r.L + D) - m0
        to_break = (r.L + D) - m0 if r.s > 0 else m0 - (r.L - D)
        p_rw = float(np.clip(to_break / (to_hold + to_break), 0, 1)) if (to_hold + to_break) > 0 else None
        side = "A" if r.s > 0 else "B"
        hist = []
        for jj in range(5, -1, -1):
            mark = int(r.bar_end) - jj * NS_MIN
            Z, P, med, _ = e.zone(s, mark, side, r.L, r.b) if mark in s.mark_idx else (np.nan, np.nan, np.nan, np.nan)
            H = e.zone_history_pct(s, mark, side, r.L, r.b) if mark in s.mark_idx else np.nan
            hist.append({"lag": jj, "Z": Z, "P": P, "med": med, "pct": H})
        ev = {c: getattr(r, c) for c in ("set", "s", "layer", "ident", "type", "L", "dist", "b", "atr_es", "ratio",
                                         "members", "n_members", "mu_anchor", "Z_e", "Z_e1", "Z_e5", "med_e", "pct_e",
                                         "pct_min_prior", "wall", "prewall", "wall_reg", "wall_a1", "mu_book", "held",
                                         "absorbed", "aggr_vol_toward", "mu_ta", "mu_opt", "S", "layers", "er", "er_cut",
                                         "chop", "agree", "agree_cut", "vixy_ret", "vix_pct", "regime_votes",
                                         "outcome")}
        ev.update({"key": f"{r.set}|{int(r.bar_end)}|{r.ident}|{int(r.s)}", "i": i, "res_i": res_i, "D": D,
                   "m0": m0, "p_rw": p_rw, "excess": (float(r.outcome == "HOLD") - p_rw)
                   if p_rw is not None and r.outcome != "TIMEOUT" else None,
                   "raced": outcome, "zone_hist": hist})
        out.append(ev)
    return out, mismatch


def _context(e, s, d: date, ends: np.ndarray, inp: dict) -> dict:
    closes, opens = e.minute_closes(d)
    c = closes.reindex(closes.index.union(ends)).sort_index().ffill().reindex(ends)
    minute = (ends - e.ns(d, 9, 30)) // NS_MIN
    rets = {}
    for sym in ETF_ORDER:
        if sym in c and np.isfinite(opens.get(sym, np.nan)):
            rets[sym] = list((c[sym] / opens[sym] - 1).to_numpy())
    return {"er": list(s.er.reindex(ends).to_numpy()), "er_cut": [inp["er_cut"].get(int(m), np.nan) for m in minute],
            "agree": list(s.agree.reindex(ends).to_numpy()), "agree_cut": [inp["ag_cut"].get(int(m), np.nan) for m in minute],
            "vixy_ret": list(s.vixy_ret.reindex(ends).to_numpy()),
            "spy": list(c["SPY"].to_numpy()) if "SPY" in c else [], "rets": rets,
            "n_etfs": len([x for x in e.ETFS if x in rets])}


def _book(s, ends: np.ndarray) -> dict:
    """Resting size per bar close (the minute mark at the bar's end): bids from the best bid down, asks from the best
    ask up, one entry per tick, within the ±60-point window the study stored."""
    marks = s.marks.set_index("mark")
    cols, allsz, pmin, pmax = [], [], math.inf, -math.inf
    for E in ends:
        E = int(E)
        if E not in marks.index:
            cols.append(None)
            continue
        bb, ba = float(marks.at[E, "bb"]), float(marks.at[E, "ba"])
        col = [bb, ba]
        for side, ref, sign in (("B", bb, -1), ("A", ba, 1)):
            px, sz = s.book.get((E, side), (np.array([]), np.array([])))
            if len(px) == 0:
                col.append([])
                continue
            off = np.round((px - ref) * sign / TICK).astype(int)
            ok = off >= 0
            arr = np.zeros(int(off[ok].max()) + 1 if ok.any() else 0, dtype=int)
            arr[off[ok]] = sz[ok]
            col.append(arr.tolist())
            allsz.append(sz[ok])
            pmin, pmax = min(pmin, float(px.min())), max(pmax, float(px.max()))
        cols.append(col)
    flat = np.concatenate(allsz) if allsz else np.array([0])
    flat = flat[flat > 0]
    return {"tick": TICK, "cols": cols, "pmin": pmin, "pmax": pmax,
            "p50": float(np.percentile(flat, 50)) if len(flat) else 1.0,
            "p90": float(np.percentile(flat, 90)) if len(flat) else 1.0,
            "p995": float(np.percentile(flat, 99.5)) if len(flat) else 1.0}


# ---------------------------------------------------------------------------------------------------- reviewer flags
def flags(day: str | None = None) -> list[dict]:
    if not FLAGS_PATH.exists():
        return []
    out = []
    for line in FLAGS_PATH.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if day is None or rec.get("day") == day:
            out.append(rec)
    return out


def add_flag(body: dict) -> dict:
    day = str(body.get("day", ""))
    if day not in listed_days():
        raise ValueError("day must be a study session")
    kind = str(body.get("kind", ""))
    if kind not in FLAG_KINDS:
        raise ValueError(f"kind must be one of {FLAG_KINDS}")
    note = str(body.get("note", "")).strip()
    if len(note) > 4000:
        raise ValueError("note is longer than 4000 characters")
    rec = {"recorded_at": datetime.now(ET).isoformat(timespec="seconds"), "day": day, "kind": kind,
           "k": parse_k(str(body.get("k", "0.10"))), "note": note}
    if body.get("t") is not None:
        rec["t"] = int(body["t"])
        rec["time_et"] = datetime.fromtimestamp(rec["t"], ET).strftime("%H:%M")
    if body.get("price") is not None:
        rec["price_es"] = round(float(body["price"]), 2)
    if body.get("event"):
        rec["event"] = str(body["event"])[:300]
    with _lock:
        FLAGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with FLAGS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    return rec


# ---------------------------------------------------------------------------------------------------- json
def _f(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _clean(obj: Any) -> Any:
    """JSON-safe: numpy scalars to Python, non-finite floats to None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _f(obj)
    if isinstance(obj, date):
        return obj.isoformat()
    return obj
