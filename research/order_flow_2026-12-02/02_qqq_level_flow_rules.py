"""QQQ level touches x order flow: do manual flow rules tell a level that breaks from one that holds?

PRE-REGISTERED 2026-12-02 ~22:25 ET, before any QQQ tick was fetched or any outcome computed.
User: "run another mechanical test of the order flow on a smaller subset ... the past month on QQQ,
using the levels we have ... apply manual rules ... so we can decide whether to pull further data and
add to the retraining matrix."

WINDOW: 2026-09-01..2026-09-30 (21 sessions). The literal past month (November) is inside the sealed
Oct-Nov 2026 test window (SPY/intraday units sealed from 2026-10-01), and this test is a selection
decision, so September 2026 (the most recent unsealed month) is used instead.

DATA (all raw, unadjusted prices, consistent with option strikes):
  * Alpaca SIP raw daily bars -> PDH/PDL/PDC, 5DH/5DL, ATR20 (mean true range of the prior 20 sessions).
  * Alpaca SIP raw 1-minute bars incl. extended hours -> premarket high/low (04:00-09:30), opening
    range high/low (09:30-10:00), and touch/outcome detection (bar high/low).
  * Alpaca SIP trades + NBBO quotes -> per-minute flow (definitions in 01_l1_flow_feasibility.py).
    "Book" here means TOP OF BOOK only (NBBO sizes): no depth-of-book history exists.
  * Dealer levels: QQQ gamma ladder snapshots (Data/dealer_positioning/QQQ/snapshots). Per session, the
    last snapshot before 10:00 ET -> call wall, put wall, gamma flip (strategies.dealer_positioning.levels
    ._core_levels_from_ladder, magnet quantile 0.9). Fixed for the session; sessions without one get none.

LEVELS (all known by 10:00 ET): prior PDH PDL PDC 5DH 5DL; premarket PMH PML; opening ORH ORL; dealer
CW PW FLIP; round = every $5 multiple. Levels within 0.03 x ATR of a higher-priority level are merged
(priority dealer > prior > premarket > opening > round). PSEUDO controls: each non-round true level
+/- 0.5 x ATR, kept only if >= 0.1 x ATR from every true level (E16 design).

EVENT (touch): scan 1-minute bars starting 10:00..15:29 ET. A level is ARMED when a bar closes >= 0.10 x ATR
away from it; the approach direction s = +1 if price is below (moving up into it), -1 if above. A TOUCH
is the first armed bar whose range reaches within 0.02 x ATR of the level. Decision time = that bar's end.
After a touch the level disarms until its outcome resolves and price is again >= 0.10 x ATR away.
At most 3 touches per level per session.

OUTCOME (race from M0 = NBBO mid at the touch bar's end, next 30 one-minute bars, same session):
  RUN  = price moves D = 0.10 x ATR20 further in the approach direction before it moves D back;
  HOLD = moves D back first; a bar touching both = ambiguous (counted as neither); else TIMEOUT.
  Trade P&L for a rule: +D if its predicted side wins, -D if it loses, at timeout direction x (mid at 30
  min - M0); cost 1 bp round trip (QQQ shares). Robustness: same race from the next minute's mid.

FLOW FEATURES at the touch minute k (signed by s so that + means "pushing through the level"):
  ofi5z = s * OFI over minutes k-4..k / (trailing 60-min sd of 1-min OFI before k x sqrt 5); same for
  cvd5z (signed trade volume) and iso5z (signed intermarket-sweep volume); qi_s = s * top-of-book size
  imbalance at the end of k; approach = s * (mid_k - mid_{k-5}) / ATR (candle baseline).

RULES (fixed now):
  R1 CONFIRM_OFI       ofi5z >= 1                      -> predict RUN
  R2 CONFIRM_CVD       cvd5z >= 1                      -> predict RUN
  R3 ABSORPTION        cvd5z >= 1 and ofi5z <= 0       -> predict HOLD (aggressors hit, passive side reloads)
  R4 SWEEP_EXHAUSTION  iso5z >= 1.5                    -> predict HOLD (01 found sweeps mildly reverse)
  R5 BOOK_PRESSURE     qi_s >= 0.33                    -> predict RUN
  R6 QUIET_APPROACH    |ofi5z| < 0.5 and |cvd5z| < 0.5 -> predict HOLD
  C1 FAST_APPROACH     approach >= 0.15                -> predict RUN (candle-only comparator)

METRIC: lift = P(predicted side wins | rule fires) - P(that side wins | all touches in the same set).
Session-bootstrap 95% CI (2,000 draws), MDE = 2.8 x SE, Benjamini-Hochberg (q 0.05) across R1-R6 on
true levels. Also reported: per family, at pseudo levels (flow anywhere vs at levels), by month half,
P&L per trade, and the QQQ replication of the 01 minute-level association.

DECISION (fixed now):
  PULL MORE DATA (about 6 unsealed months of QQQ and SPY ticks, overnight) if >= 1 of R1-R6 on true levels
    has lift >= +8 pts with the same sign in both halves of the month, or a BH-surviving CI. More data
    costs nothing but fetch time, so the screen bar is deliberately low.
  ADD TO RETRAINING MATRIX only after the pulled data confirms (BH-surviving lift, or the minute-level
    ofi_10 -> fwd_10 association with CI excluding 0). Not decidable from one month.
  WEAK for level rules if all R1-R6 have |lift| < 3 pts and MDE <= 10 pts (not expected with one month).

    .venv/bin/python -u research/order_flow_2026-12-02/02_qqq_level_flow_rules.py --cache <tick cache dir>
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
from datetime import date, datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("flow01", HERE / "01_l1_flow_feasibility.py")
flow01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flow01)
from strategies.dealer_positioning.levels import _core_levels_from_ladder  # noqa: E402

ET = ZoneInfo("America/New_York")
SYM = "QQQ"
START, END = date(2026, 9, 1), date(2026, 9, 30)
SEED = 20261202
DRAWS = 2000
ARM, EPS, D_ATR, HORIZON, MAX_TOUCH = 0.10, 0.02, 0.10, 30, 3
MERGE, PSEUDO_OFF, PSEUDO_MIN = 0.03, 0.5, 0.10
COST_BP = 1.0
PRIORITY = {"dealer": 0, "prior": 1, "premarket": 2, "opening": 3, "round": 4}
RULES = {
    "R1_CONFIRM_OFI": ("RUN", lambda e: e.ofi5z >= 1),
    "R2_CONFIRM_CVD": ("RUN", lambda e: e.cvd5z >= 1),
    "R3_ABSORPTION": ("HOLD", lambda e: (e.cvd5z >= 1) & (e.ofi5z <= 0)),
    "R4_SWEEP_EXHAUSTION": ("HOLD", lambda e: e.iso5z >= 1.5),
    "R5_BOOK_PRESSURE": ("RUN", lambda e: e.qi_s >= 0.33),
    "R6_QUIET_APPROACH": ("HOLD", lambda e: (e.ofi5z.abs() < 0.5) & (e.cvd5z.abs() < 0.5)),
    "C1_FAST_APPROACH": ("RUN", lambda e: e.approach >= 0.15),
}
FLOW_RULES = [r for r in RULES if r.startswith("R")]


def bars(f: "flow01.Fetcher", timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
    rows, tok = [], None
    while True:
        p = {"symbols": SYM, "timeframe": timeframe, "start": start.isoformat(), "end": end.isoformat(),
             "adjustment": "raw", "feed": "sip", "limit": 10000}
        if tok:
            p["page_token"] = tok
        f.last = 0.0
        r = f.s.get("https://data.alpaca.markets/v2/stocks/bars", params=p, timeout=60)
        r.raise_for_status()
        j = r.json()
        rows.extend((j.get("bars") or {}).get(SYM, []))
        tok = j.get("next_page_token")
        if not tok:
            break
    df = pd.DataFrame(rows).rename(columns={"t": "ts", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df[["ts", "open", "high", "low", "close", "volume"]]


def daily_levels(daily: pd.DataFrame) -> pd.DataFrame:
    d = daily.copy()
    d["session"] = d["ts"].dt.tz_convert(ET).dt.date
    d = d.set_index("session")
    tr = np.maximum(d["high"] - d["low"], np.maximum((d["high"] - d["close"].shift()).abs(),
                                                     (d["low"] - d["close"].shift()).abs()))
    out = pd.DataFrame({"PDH": d["high"].shift(), "PDL": d["low"].shift(), "PDC": d["close"].shift(),
                        "5DH": d["high"].rolling(5).max().shift(), "5DL": d["low"].rolling(5).min().shift(),
                        "ATR20": tr.rolling(20).mean().shift()})
    return out


def dealer_levels(sess: date) -> dict:
    cutoff = pd.Timestamp(datetime.combine(sess, dtime(10, 0), ET)).tz_convert("UTC")
    files = sorted(glob.glob(str(ROOT / f"Data/dealer_positioning/{SYM}/snapshots/gamma_ladder_{sess:%Y%m%d}T*.csv")))
    best = None
    for fpath in files:
        stamp = pd.Timestamp(datetime.strptime(Path(fpath).name[13:28], "%Y%m%dT%H%M%S"), tz="UTC")
        if stamp < cutoff:
            best = fpath
    if best is None:
        return {}
    lad = pd.read_csv(best)
    ts = pd.to_datetime(lad["timestamp"].iloc[0], utc=True)
    if ts >= cutoff:
        return {}
    core = _core_levels_from_ladder(lad, float(lad["spot"].iloc[0]), 0.9)
    return {"CW": core.get("call_wall"), "PW": core.get("put_wall"), "FLIP": core.get("gamma_flip"),
            "_snapshot_ts": str(ts)}


def session_levels(sess: date, dl: pd.Series, m1: pd.DataFrame, atr: float) -> tuple[list, list, dict]:
    et = m1["ts"].dt.tz_convert(ET)
    day = m1[et.dt.date == sess]
    t = day["ts"].dt.tz_convert(ET).dt.time
    pm = day[(t >= dtime(4, 0)) & (t < dtime(9, 30))]
    orb = day[(t >= dtime(9, 30)) & (t < dtime(10, 0))]
    rth = day[(t >= dtime(9, 30)) & (t < dtime(16, 0))]
    raw = [("prior", k, float(dl[k])) for k in ("PDH", "PDL", "PDC", "5DH", "5DL") if np.isfinite(dl[k])]
    if len(pm):
        raw += [("premarket", "PMH", float(pm["high"].max())), ("premarket", "PML", float(pm["low"].min()))]
    if len(orb):
        raw += [("opening", "ORH", float(orb["high"].max())), ("opening", "ORL", float(orb["low"].min()))]
    dlev = dealer_levels(sess)
    raw += [("dealer", k, float(dlev[k])) for k in ("CW", "PW", "FLIP") if dlev.get(k) is not None and np.isfinite(dlev[k])]
    lo, hi = float(rth["low"].min()) - atr, float(rth["high"].max()) + atr
    raw += [("round", f"R{p:g}", float(p)) for p in np.arange(np.ceil(lo / 5) * 5, hi, 5.0)]
    raw.sort(key=lambda x: PRIORITY[x[0]])
    true: list = []
    for fam, name, px in raw:
        if all(abs(px - q[2]) >= MERGE * atr for q in true):
            true.append((fam, name, px))
    prices = np.array([q[2] for q in true])
    pseudo = []
    for fam, name, px in true:
        if fam == "round":
            continue
        for off in (-PSEUDO_OFF, PSEUDO_OFF):
            p = px + off * atr
            if np.min(np.abs(prices - p)) >= PSEUDO_MIN * atr:
                pseudo.append((fam, f"{name}{'+' if off > 0 else '-'}", p))
    return true, pseudo, dlev


def flow_frame(q: pd.DataFrame, t: pd.DataFrame, sess: date) -> tuple[pd.DataFrame, dict]:
    df, meta = flow01.minute_features(q, t, sess)
    for col in ("ofi_1", "sv_1", "iso_sv_1"):
        sd = df[col].rolling(60, min_periods=20).std().shift(1)
        df[col.replace("_1", "_5z")] = df[col].rolling(5, min_periods=5).sum() / (sd * np.sqrt(5))
    return df, meta


def race(hi: np.ndarray, lo: np.ndarray, mid: np.ndarray, k: int, m0: float, s: int, d: float) -> tuple[str, float]:
    end = min(len(hi) - 1, k + HORIZON)
    for j in range(k + 1, end + 1):
        up, dn = hi[j] >= m0 + d, lo[j] <= m0 - d
        run, hold = (up, dn) if s > 0 else (dn, up)
        if run and hold:
            return "AMBIG", np.nan
        if run:
            return "RUN", d
        if hold:
            return "HOLD", -d
    if end <= k:
        return "TIMEOUT", np.nan
    return "TIMEOUT", s * (mid[end] - m0)


def touches(levels: list, is_true: bool, sess: date, rth: pd.DataFrame, fl: pd.DataFrame, atr: float) -> list[dict]:
    minute = rth["minute"].to_numpy()
    hi, lo, cl = rth["high"].to_numpy(), rth["low"].to_numpy(), rth["close"].to_numpy()
    mid = fl["mid_end"].to_numpy()
    out = []
    for fam, name, L in levels:
        armed, side, n_touch, busy_until = False, 0, 0, -1
        for k in range(len(minute)):
            m = minute[k]
            if m > 359:
                break
            if m < 30:  # pre-10:00: track arming only; a touch here consumes the approach
                if lo[k] - EPS * atr <= L <= hi[k] + EPS * atr:
                    armed = False
                elif abs(cl[k] - L) >= ARM * atr:
                    armed, side = True, int(np.sign(cl[k] - L))
                continue
            if k <= busy_until:
                continue
            if not armed:
                if abs(cl[k] - L) >= ARM * atr:
                    armed, side = True, int(np.sign(cl[k] - L))
                continue
            touched = (hi[k] >= L - EPS * atr) if side < 0 else (lo[k] <= L + EPS * atr)
            if not touched:
                if abs(cl[k] - L) >= ARM * atr:
                    side = int(np.sign(cl[k] - L))
                continue
            s = -side
            m0 = mid[m]
            d = D_ATR * atr
            res, pnl = race(hi, lo, mid_from(mid, minute), k, m0, s, d)
            res1, pnl1 = (race(hi, lo, mid_from(mid, minute), k + 1, mid[m + 1], s, d)
                          if m + 1 < len(mid) and k + 1 < len(minute) else ("TIMEOUT", np.nan))
            row = fl.iloc[m]
            m5 = mid[m - 5] if m >= 5 else np.nan
            out.append({"session": str(sess), "family": fam, "level": name, "true": is_true, "price": L,
                        "minute": int(m), "s": s, "m0": m0, "atr": atr, "outcome": res, "pnl": pnl,
                        "outcome_d1": res1, "pnl_d1": pnl1,
                        "ofi5z": s * row["ofi_5z"], "cvd5z": s * row["sv_5z"], "iso5z": s * row["iso_sv_5z"],
                        "qi_s": s * row["qi"], "approach": s * (m0 - m5) / atr})
            n_touch += 1
            armed = False
            busy_until = k + (HORIZON if res == "TIMEOUT" else _resolve_len(hi, lo, k, m0, d))
            if n_touch >= MAX_TOUCH:
                break
    return out


def mid_from(mid: np.ndarray, minute: np.ndarray) -> np.ndarray:
    return mid[minute]


def _resolve_len(hi, lo, k, m0, d) -> int:
    end = min(len(hi) - 1, k + HORIZON)
    for j in range(k + 1, end + 1):
        if hi[j] >= m0 + d or lo[j] <= m0 - d:
            return j - k
    return HORIZON


def lift_stats(ev: pd.DataFrame, rule: str, rng) -> dict:
    side, fn = RULES[rule]
    ev = ev[ev["outcome"].isin(["RUN", "HOLD", "TIMEOUT"])].copy()
    if ev.empty:
        return {"rule": rule, "n_all": 0, "n_fired": 0}
    fired = fn(ev).fillna(False).to_numpy(bool)
    win = (ev["outcome"] == side).to_numpy(float)
    sign = 1.0 if side == "RUN" else -1.0
    pnl_bp = sign * ev["pnl"].to_numpy(float) / ev["m0"].to_numpy(float) * 1e4 - COST_BP
    codes, uniq = pd.factorize(ev["session"])
    nS = len(uniq)
    a_w = np.bincount(codes[fired], win[fired], nS)
    a_n = np.bincount(codes[fired], minlength=nS).astype(float)
    b_w = np.bincount(codes, win, nS)
    b_n = np.bincount(codes, minlength=nS).astype(float)
    pv = np.where(np.isfinite(pnl_bp), pnl_bp, 0.0)
    p_f = np.bincount(codes[fired], pv[fired], nS)
    if a_n.sum() == 0:
        return {"rule": rule, "predict": side, "n_all": int(len(ev)), "n_fired": 0, "base": win.mean()}
    est = a_w.sum() / a_n.sum() - b_w.sum() / b_n.sum()
    draws = np.full(DRAWS, np.nan)
    for i in range(DRAWS):
        pick = rng.integers(0, nS, nS)
        if a_n[pick].sum() > 0:
            draws[i] = a_w[pick].sum() / a_n[pick].sum() - b_w[pick].sum() / b_n[pick].sum()
    draws = draws[np.isfinite(draws)]
    se = draws.std(ddof=1)
    p_two = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    halves = []
    for lo_d, hi_d in (("2026-09-01", "2026-09-15"), ("2026-09-16", "2026-09-30")):
        h = ev["session"].between(lo_d, hi_d).to_numpy()
        fh = fired & h
        halves.append(win[fh].mean() - win[h].mean() if fh.sum() else np.nan)
    return {"rule": rule, "predict": side, "n_all": int(len(ev)), "n_fired": int(fired.sum()),
            "hit_fired": win[fired].mean() if fired.sum() else np.nan, "base": win.mean(),
            "lift_pts": 100 * est, "ci_lo": 100 * np.percentile(draws, 2.5), "ci_hi": 100 * np.percentile(draws, 97.5),
            "mde_pts": 100 * 2.8 * se, "p_boot": p_two, "lift_h1": 100 * halves[0], "lift_h2": 100 * halves[1],
            "pnl_bp_fired": p_f.sum() / max(a_n.sum(), 1),
            "pnl_bp_all_same_side": float(np.nanmean(pnl_bp)) if len(pnl_bp) else np.nan}


def bh(p: list[float], q: float = 0.05) -> list[bool]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    passed = np.zeros(len(p), bool)
    passed[order[:k]] = True
    return passed.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    f = flow01.Fetcher()
    daily = bars(f, "1Day", datetime(2026, 7, 1, tzinfo=ET), datetime(2026, 10, 1, tzinfo=ET))
    dl = daily_levels(daily)
    m1 = bars(f, "1Min", datetime(2026, 8, 31, 4, 0, tzinfo=ET), datetime(2026, 9, 30, 20, 0, tzinfo=ET))
    sessions = [d for d in dl.index if START <= d <= END]
    rng = np.random.default_rng(SEED)
    events, metas, frames, level_log = [], [], [], []
    for sess in sessions:
        atr = float(dl.at[sess, "ATR20"])
        true, pseudo, dlev = session_levels(sess, dl.loc[sess], m1, atr)
        q, t = flow01.load_day(f, SYM, sess, args.cache)
        fl, meta = flow_frame(q, t, sess)
        frames.append(fl)
        et = m1["ts"].dt.tz_convert(ET)
        rth = m1[(et.dt.date == sess) & (et.dt.time >= dtime(9, 30)) & (et.dt.time < dtime(16, 0))].copy()
        open_ts = pd.Timestamp(datetime.combine(sess, dtime(9, 30), ET))
        rth["minute"] = ((rth["ts"] - open_ts).dt.total_seconds() // 60).astype(int)
        if len(rth) != 390 or rth["minute"].iloc[0] != 0:
            meta["bar_gap"] = int(390 - len(rth))
            rth = rth.set_index("minute").reindex(range(390)).ffill().reset_index()  # rare missing bars
        events += touches(true, True, sess, rth, fl, atr)
        events += touches(pseudo, False, sess, rth, fl, atr)
        level_log.append({"session": str(sess), "atr20": atr, "n_true": len(true), "n_pseudo": len(pseudo),
                          "dealer_snapshot": dlev.get("_snapshot_ts"),
                          "levels": {n: round(p, 2) for _, n, p in true if not n.startswith("R")}})
        metas.append(meta)
        print(f"{sess}: ATR {atr:.2f} levels {len(true)}+{len(pseudo)} touches so far {len(events)} "
              f"({f.requests} req)", flush=True)
    ev = pd.DataFrame(events)
    ev.to_csv(args.out / "QQQ_level_touch_events.csv", index=False)
    pd.DataFrame(metas).to_csv(args.out / "QQQ_session_meta.csv", index=False)
    (args.out / "QQQ_levels_by_session.json").write_text(json.dumps(level_log, indent=1, default=str))
    fl_all = pd.concat(frames, ignore_index=True)
    fl_all.to_parquet(args.out / "QQQ_minute_flow.parquet", index=False)

    rows = []
    for scope, sub in [("true_all", ev[ev["true"]]), ("pseudo_all", ev[~ev["true"]])] + \
            [(f"true_{fam}", ev[ev["true"] & (ev["family"] == fam)]) for fam in PRIORITY]:
        for rule in RULES:
            rows.append({"scope": scope, **lift_stats(sub, rule, rng)})
    res = pd.DataFrame(rows)
    res["bh_pass"] = pd.Series([None] * len(res), dtype=object)
    prim = res[(res["scope"] == "true_all") & res["rule"].isin(FLOW_RULES)]
    res.loc[prim.index, "bh_pass"] = bh(prim["p_boot"].tolist())
    res.to_csv(args.out / "QQQ_rule_lifts.csv", index=False)

    base = (ev[ev["outcome"].isin(["RUN", "HOLD", "TIMEOUT"])]
            .groupby(["true", "family"])["outcome"].value_counts(normalize=True).unstack().round(3))
    base.to_csv(args.out / "QQQ_touch_base_rates.csv")
    d1 = ev[ev["true"] & ev["outcome_d1"].isin(["RUN", "HOLD", "TIMEOUT"])].copy()
    d1["outcome"], d1["pnl"] = d1["outcome_d1"], d1["pnl_d1"]
    rob = pd.DataFrame([{"scope": "true_all_delay1", **lift_stats(d1, r, rng)} for r in RULES])
    rob.to_csv(args.out / "QQQ_rule_lifts_delay1.csv", index=False)

    assoc = []
    for x, y in [("ofi_1", "ret_1"), ("sv_1", "ret_1"), ("ofi_10", "fwd_10"), ("sv_10", "fwd_10"),
                 ("iso_sv_10", "fwd_5"), ("sv_10", "fwd_1"), ("ofi_10", "fwd_skip10")]:
        assoc.append(flow01.spearman_by_day(fl_all, x, y))
    pd.DataFrame(assoc).to_csv(args.out / "QQQ_flow_spearman.csv", index=False)

    pd.set_option("display.width", 250)
    cols = ["scope", "rule", "predict", "n_all", "n_fired", "hit_fired", "base", "lift_pts", "ci_lo", "ci_hi",
            "mde_pts", "lift_h1", "lift_h2", "pnl_bp_fired", "pnl_bp_all_same_side", "bh_pass"]
    print(res[res["scope"].isin(["true_all", "pseudo_all"])][cols].round(3).to_string(index=False))
    print(res[~res["scope"].isin(["true_all", "pseudo_all"]) & res["rule"].isin(["R1_CONFIRM_OFI", "R3_ABSORPTION"])]
          [cols[:12]].round(3).to_string(index=False))
    print(rob[cols[1:15]].round(3).to_string(index=False))
    print(base.to_string())
    print(pd.DataFrame(assoc).round(3).to_string(index=False))
    print(json.dumps({"requests": f.requests, "events": len(ev), "true_events": int(ev["true"].sum())}))


if __name__ == "__main__":
    main()
