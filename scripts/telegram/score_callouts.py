"""Score Telegram option callouts against real 1-minute option trade bars.

Rules were fixed before any outcome was inspected (research/telegram_callouts_2026-12-02/README.md).

Ideas. Events (entries, closes) are grouped per resolved contract symbol in alert-time
order. The first entry opens an idea; later entries (adds, the same trade re-posted in
another format) fold into it; closes attach to it; an entry after a full close opens a
new idea. Claims with a contract attach to the open idea for that symbol; ticker-only
claims ("$1.40 on DOX here!") attach to the latest idea on that root opened within the
previous 5 trading days.

Times. t0 = the ORIGINAL post time (VIP time for forwarded posts). Bars are trade prints
stamped at the minute start; a bar at minute m covers trades in [m, m+1).

Checks on THEIR prices (did it print?):
* entry_verified: the stated entry price lies within [low, high] of bars in [t0-5m, t0+5m]
  (tolerance: max($0.01, 1%)). No bar in that window -> 'no_print'.
* entry_actionable: the stated entry printed from the post minute to +2 min (prints before
  the post do not count: a reader could not have bought there).
* exit_verified: the same +-5 min check for each stated close price at its post time.
* claim_achieved: a claimed peak price (or entry x (1 + claimed %)) was printed between t0
  and the claim's post time.

Follower P&L (what someone acting on the alert could have done), per contract, gross of
commissions:
* fill: the first bar starting >= minute(t0) + 1 min. Mid = that bar's VWAP; conservative =
  its high on a buy / low on a sell. In-session alerts with no bar within 15 min -> no fill.
  Alerts outside 09:30-16:00 ET fill at the next session's first bar ('overnight').
* R1 mirror: exit at each of their posted closes (fill rule above, at the close post time),
  weighted by closed quantity when every close states one, else equally. Only ideas with
  a posted close.
* R2 hold: exit at the last bar of min(expiry, fill day + 15 trading days), all ideas.
  Expired out-of-the-money contracts end at their last print (a small bias in the callers'
  favour: true value is 0).
* R3 first signal: exit at the first posted close OR result claim ("+50%"), whichever comes
  first; ideas with any such post. (Added with entry_actionable after one smoke-run trade was
  inspected, before any aggregate outcome was computed.)
* R4 follow-all: R3 where a close/claim was posted, else R2. The only rule that covers every
  idea without letting the channel's choice of what to report pick the sample.
* MFE: best high after the fill through the R2 exit (an upper bound nobody can bank).

Control (timing skill). Same contract, same day, entries at every minute with a print
between 09:35 and 15:45 ET (mid prices):
* R2 control: hold from that minute to the same R2 exit; excess = follower R2 - mean control.
* R1/R3 control (same-day trades only): duration-matched, exit = the first print at
  least the idea's holding time later; excess = follower R1 - mean control.
Significance: t-statistic on per-day mean returns (ideas on the same day are not
independent). MDE = 2.8 x SE (80% power, two-sided 5%).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from core.calendar.us_market_calendar import is_trading_day, next_trading_day  # noqa: E402

ET = "America/New_York"
TOL_ABS, TOL_REL = 0.01, 0.01
MAX_HOLD_TDAYS = 15
ALIAS_ROOT = {"SPXW": "SPX", "NDXP": "NDX"}


# ---------------------------------------------------------------- bars

def load_bars(path: Path) -> pd.DataFrame:
    b = pd.DataFrame(json.loads(path.read_text()))
    b["t"] = pd.to_datetime(b["t"], utc=True)
    b["et"] = b["t"].dt.tz_convert(ET)
    return b.set_index("t").sort_index()


def in_session(ts: pd.Timestamp) -> bool:
    e = ts.tz_convert(ET)
    return is_trading_day(e.date()) and time(9, 30) <= e.time() < time(16, 0)


def window_range(b: pd.DataFrame, t: pd.Timestamp, minutes: int = 5) -> tuple[float, float] | None:
    w = b.loc[t.floor("min") - pd.Timedelta(minutes=minutes): t.floor("min") + pd.Timedelta(minutes=minutes)]
    return (float(w.l.min()), float(w.h.max())) if len(w) else None


def verify(b: pd.DataFrame, t: pd.Timestamp, price: float | None) -> tuple[str, float | None]:
    if price is None or not np.isfinite(price):
        return "no_price", None
    r = window_range(b, t)
    if r is None:
        return "no_print", None
    lo, hi = r
    tol = max(TOL_ABS, TOL_REL * price)
    if lo - tol <= price <= hi + tol:
        return "verified", 0.0
    gap = (price - hi) / price if price > hi else (price - lo) / price
    return ("above_range" if price > hi else "below_range"), float(gap)


def actionable(b: pd.DataFrame, t: pd.Timestamp, price: float | None, minutes: int = 2) -> str:
    """Was the stated price on offer from the post minute onward (what a reader could get)?
    'actionable' = printed within [minute(t), minute(t) + 2 min]; prints before the post
    do not count."""
    if price is None or not np.isfinite(price):
        return "no_price"
    w = b.loc[t.floor("min"): t.floor("min") + pd.Timedelta(minutes=minutes)]
    if not len(w):
        return "no_print"
    tol = max(TOL_ABS, TOL_REL * price)
    return "actionable" if float(w.l.min()) - tol <= price <= float(w.h.max()) + tol else "not_actionable"


def fill(b: pd.DataFrame, t: pd.Timestamp, side: str) -> dict | None:
    """First bar starting at or after minute(t) + 1 min."""
    after = b.loc[t.floor("min") + pd.Timedelta(minutes=1):]
    if not len(after):
        return None
    row, bt = after.iloc[0], after.index[0]
    lag = (bt - t).total_seconds() / 60
    if in_session(t) and lag > 15:
        return None
    return {"t": bt, "mid": float(row.vw), "cons": float(row.h if side == "buy" else row.l), "lag_min": lag,
            "overnight": not in_session(t)}


def final_day(fill_day: date, expiry: date) -> date:
    d = fill_day
    for _ in range(MAX_HOLD_TDAYS):
        if d >= expiry:
            break
        d = next_trading_day(d)
    return min(d, expiry)


def r2_exit(b: pd.DataFrame, fill_t: pd.Timestamp, expiry: date) -> dict | None:
    end_day = final_day(fill_t.tz_convert(ET).date(), expiry)
    w = b[(b.index > fill_t) & (b.et.dt.date <= end_day) & (b.et.dt.time < time(16, 15))]
    if not len(w):
        return None
    last = w.iloc[-1]
    stale = last.et.date() < end_day or last.et.time() < time(15, 30)
    return {"t": w.index[-1], "mid": float(last.vw), "cons": float(last.l), "stale": bool(stale),
            "mfe": float(w.h.max())}


def control_r2(b: pd.DataFrame, day: date, exit_mid: float) -> float | None:
    d = b[(b.et.dt.date == day) & (b.et.dt.time >= time(9, 35)) & (b.et.dt.time <= time(15, 45))]
    d = d[d.vw > 0]
    return float(np.mean(exit_mid / d.vw.values - 1)) if len(d) >= 5 else None


def control_r1(b: pd.DataFrame, day: date, hold: pd.Timedelta) -> float | None:
    d = b[(b.et.dt.date == day) & (b.vw > 0)]
    s = d[(d.et.dt.time >= time(9, 35)) & (d.et.dt.time <= time(15, 45))]
    if len(s) < 5:
        return None
    idx = d.index.values
    out = []
    for t, p in zip(s.index.values, s.vw.values):
        j = np.searchsorted(idx, t + np.timedelta64(int(hold.total_seconds()), "s"))
        if j < len(idx):
            out.append(d.vw.values[j] / p - 1)
    return float(np.mean(out)) if len(out) >= 5 else None


# ---------------------------------------------------------------- ideas

def attach_symbols(df: pd.DataFrame, resolution: Path) -> pd.DataFrame:
    res = pd.read_json(resolution, lines=True, convert_dates=False, dtype=False)
    res["expiry"] = res["expiry"].where(res["expiry"].notna(), None)
    res["dte_hint"] = res["dte_hint"].where(res["dte_hint"].notna(), None)
    key = lambda r: (r.root, float(r.strike), r.right, r.expiry if isinstance(r.expiry, str) else None,
                     float(r.dte_hint) if r.dte_hint is not None and r.dte_hint == r.dte_hint else None,
                     str(r.posted))
    m = {key(r): r.symbol for r in res.itertuples()}
    df = df.copy()
    df["posted"] = pd.to_datetime(df.alert_utc, utc=True).dt.tz_convert(ET).dt.date
    df["symbol"] = [m.get(key(r)) if r.strike == r.strike and r.right else None for r in df.itertuples()]
    return df


def build_ideas(df: pd.DataFrame, clock: str = "alert") -> tuple[list[dict], pd.DataFrame]:
    """clock='alert': original (VIP) post times; clock='seen': free-channel repost times."""
    col = "alert_utc" if clock == "alert" else "seen_utc"
    df = df.sort_values(col).reset_index(drop=True)
    df["t"] = pd.to_datetime(df[col], utc=True)
    ideas: list[dict] = []
    open_by_sym: dict[str, dict] = {}
    for r in df[df.symbol.notna() & df.kind.isin(["entry", "close", "claim"])].itertuples():
        idea = open_by_sym.get(r.symbol)
        if r.kind == "entry":
            if idea is None:
                idea = {"idea_id": len(ideas), "symbol": r.symbol, "root": r.root, "right": r.right,
                        "strike": r.strike, "t0": r.t, "price": r.price, "fmt": r.fmt, "forwarded": r.forwarded,
                        "seen_t": pd.Timestamp(r.seen_utc), "msg_id": r.msg_id, "vip_msg_id": r.vip_msg_id,
                        "expiry_stated": isinstance(r.expiry, str), "text": r.text, "adds": 0,
                        "closes": [], "claims": []}
                ideas.append(idea)
                open_by_sym[r.symbol] = idea
            else:
                idea["adds"] += 1
        elif idea is not None and r.t >= idea["t0"]:
            item = {"t": r.t, "price": r.price if r.price == r.price else None,
                    "qty": r.qty if getattr(r, "qty", None) == getattr(r, "qty", None) else None,
                    "gain": r.claimed_gain_pct if r.claimed_gain_pct == r.claimed_gain_pct else None,
                    "claimed_price": getattr(r, "claimed_price", None), "fmt": r.fmt,
                    "partial": bool(r.partial) if r.partial == r.partial else False,
                    "total_closed": r.total_closed if isinstance(r.total_closed, str) else None,
                    "msg_id": r.msg_id, "text": r.text}
            if r.kind == "close":
                idea["closes"].append(item)
                tc = item["total_closed"]
                full = (not item["partial"] and (tc is None or tc.split("/")[0] == tc.split("/")[1]))
                if full:
                    open_by_sym.pop(r.symbol, None)
            else:
                idea["claims"].append(item)
    # ticker-only claims -> latest idea on that root opened within 5 trading days
    tick = df[(df.fmt == "claim_ticker")]
    for r in tick.itertuples():
        cands = [i for i in ideas if ALIAS_ROOT.get(i["root"], i["root"]) == ALIAS_ROOT.get(r.root, r.root)
                 and i["t0"] <= r.t <= i["t0"] + pd.Timedelta(days=7)]
        if cands:
            max(cands, key=lambda i: i["t0"])["claims"].append(
                {"t": r.t, "price": None, "gain": r.claimed_gain_pct if r.claimed_gain_pct == r.claimed_gain_pct else None,
                 "claimed_price": r.claimed_price if r.claimed_price == r.claimed_price else None,
                 "fmt": r.fmt, "msg_id": r.msg_id, "text": r.text})
    return ideas, df


def expiry_of(symbol: str) -> date:
    import re
    m = re.match(r"^[A-Z]+(\d{6})[CP]\d{8}$", symbol)
    return pd.to_datetime(m.group(1), format="%y%m%d").date()


def score_idea(idea: dict, b: pd.DataFrame) -> dict:
    out = {k: idea[k] for k in ("idea_id", "symbol", "root", "right", "strike", "price", "fmt", "forwarded",
                                "msg_id", "vip_msg_id", "expiry_stated", "adds", "text")}
    t0 = idea["t0"]
    exp = expiry_of(idea["symbol"])
    out.update(t0=t0.isoformat(), seen=idea["seen_t"].isoformat(), expiry=exp.isoformat(),
               dte=int(np.busday_count(t0.tz_convert(ET).date(), exp)), n_closes=len(idea["closes"]),
               n_claims=len(idea["claims"]), bars=len(b), trades=int(b.n.sum()))
    out["entry_check"], out["entry_gap"] = verify(b, t0, idea["price"])
    out["entry_actionable"] = actionable(b, t0, idea["price"])
    f = fill(b, t0, "buy")
    out["fill_status"] = "no_fill" if f is None else ("overnight" if f["overnight"] else "ok")
    if f is None:
        return out
    out.update(fill_t=f["t"].isoformat(), fill_mid=f["mid"], fill_cons=f["cons"], fill_lag_min=f["lag_min"],
               fill_vs_stated=(f["mid"] / idea["price"] - 1) if idea["price"] else None)
    day = f["t"].tz_convert(ET).date()
    # R2 hold
    x = r2_exit(b, f["t"], exp)
    if x is not None:
        out.update(r2_exit_t=x["t"].isoformat(), r2_mid=x["mid"] / f["mid"] - 1, r2_cons=x["cons"] / f["cons"] - 1,
                   r2_stale=x["stale"], mfe=x["mfe"] / f["mid"] - 1)
        c = control_r2(b, day, x["mid"])
        out["r2_control"] = c
        out["r2_excess"] = (out["r2_mid"] - c) if c is not None else None
    # their closes: verification + R1 mirror
    closes = idea["closes"]
    if closes:
        checks, fills, w = [], [], []
        for c in closes:
            st, _ = verify(b, c["t"], c["price"])
            checks.append(st)
            cf = fill(b, max(c["t"], f["t"]), "sell")
            if cf is not None:
                fills.append(cf)
                w.append(c["qty"] if c["qty"] else 1)
        if not all(c["qty"] for c in closes):
            w = [1] * len(fills)
        out["exit_checks"] = ",".join(checks)
        out["exits_verified_share"] = float(np.mean([s == "verified" for s in checks if s != "no_price"])) \
            if any(s != "no_price" for s in checks) else None
        gains = [c["gain"] for c in closes if c["gain"] is not None]
        out["claimed_gain_mean"] = float(np.mean(gains)) if gains else None
        if fills:
            w = np.array(w, float) / np.sum(w)
            mid = float(np.dot(w, [x["mid"] for x in fills]))
            cons = float(np.dot(w, [x["cons"] for x in fills]))
            out.update(r1_mid=mid / f["mid"] - 1, r1_cons=cons / f["cons"] - 1,
                       r1_last_exit_t=fills[-1]["t"].isoformat())
            same_day = all(x["t"].tz_convert(ET).date() == day for x in fills)
            out["r1_same_day"] = same_day
            if same_day:
                hold = fills[-1]["t"] - f["t"]
                c = control_r1(b, day, hold)
                out["r1_control"] = c
                out["r1_excess"] = (out["r1_mid"] - c) if c is not None else None
    # R3 first signal: exit at the first posted close OR claim after the fill
    sigs = sorted([c["t"] for c in closes + idea["claims"] if c["t"] >= t0])
    if sigs:
        sf = fill(b, max(sigs[0], f["t"]), "sell")
        if sf is not None:
            out.update(r3_mid=sf["mid"] / f["mid"] - 1, r3_cons=sf["cons"] / f["cons"] - 1, r3_exit_t=sf["t"].isoformat())
            if sf["t"].tz_convert(ET).date() == day:
                c = control_r1(b, day, sf["t"] - f["t"])
                out["r3_control"] = c
                out["r3_excess"] = (out["r3_mid"] - c) if c is not None else None
    # R4 follow-all: R3 when a close/claim was posted, otherwise R2 (the silent ideas)
    if "r3_mid" in out:
        out.update(r4_mid=out["r3_mid"], r4_cons=out["r3_cons"], r4_excess=out.get("r3_excess"), r4_rule="R3")
    elif "r2_mid" in out:
        out.update(r4_mid=out["r2_mid"], r4_cons=out["r2_cons"], r4_excess=out.get("r2_excess"), r4_rule="R2")
    # claims: was the claimed price ever printed before the claim?
    claims = idea["claims"]
    if claims:
        ach = []
        for c in claims:
            target = c.get("claimed_price")
            if (target is None or target != target) and c.get("gain") is not None and idea["price"]:
                target = idea["price"] * (1 + c["gain"] / 100)
            if target is None or target != target or c["t"] <= t0:
                continue
            w = b.loc[t0.floor("min"): c["t"]]
            ach.append(bool(len(w)) and float(w.h.max()) >= target - max(TOL_ABS, TOL_REL * target))
        out["claims_checked"] = len(ach)
        out["claims_achieved"] = int(sum(ach))
        gains = [c["gain"] for c in claims if c.get("gain") is not None]
        out["claimed_pct_max"] = float(max(gains)) if gains else None
    return out


# ---------------------------------------------------------------- stats

def day_clustered(df: pd.DataFrame, col: str) -> dict:
    d = df[[col, "day"]].dropna()
    if len(d) < 5:
        return {"n": len(d)}
    per_day = d.groupby("day")[col].mean()
    k = len(per_day)
    se = per_day.std(ddof=1) / np.sqrt(k) if k > 1 else np.nan
    return {"n": len(d), "days": k, "mean": float(d[col].mean()), "median": float(d[col].median()),
            "win_rate": float((d[col] > 0).mean()), "day_mean": float(per_day.mean()),
            "se": float(se), "t": float(per_day.mean() / se) if se and se > 0 else None,
            "mde": float(2.8 * se) if se == se else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("callouts", type=Path)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clock", choices=["alert", "seen"], default="alert",
                    help="time every post at its original VIP time (default) or its free-channel repost time")
    a = ap.parse_args()
    bar_dir = a.raw / "option_bars"
    df = attach_symbols(pd.read_json(a.callouts, lines=True, convert_dates=False, dtype=False), bar_dir / "_resolution.jsonl")
    ideas, df = build_ideas(df, a.clock)
    rows, cache = [], {}
    for idea in ideas:
        p = bar_dir / f"{idea['symbol']}.json"
        if idea["symbol"] not in cache:
            cache.clear()
            cache[idea["symbol"]] = load_bars(p)
        rows.append(score_idea(idea, cache[idea["symbol"]]))
    s = pd.DataFrame(rows)
    s["day"] = pd.to_datetime(s.t0, utc=True).dt.tz_convert(ET).dt.date
    a.out.mkdir(parents=True, exist_ok=True)
    s.to_json(a.out / "ideas_scored.jsonl", orient="records", lines=True, force_ascii=False, date_format="iso")
    unresolved = df[df.kind.isin(["entry", "close"]) & df.symbol.isna() & df.strike.notna()]
    unresolved[["msg_id", "kind", "root", "strike", "right", "expiry", "text"]].to_json(
        a.out / "unresolved.jsonl", orient="records", lines=True, force_ascii=False)
    print(f"ideas={len(s)} unresolved entry/close records={len(unresolved)}")


if __name__ == "__main__":
    main()
