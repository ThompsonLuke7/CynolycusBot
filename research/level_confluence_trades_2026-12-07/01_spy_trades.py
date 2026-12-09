"""X1: does stacked confluence turn level touches into profitable fade trades? (exploratory, in-sample)

Events: the ES order-book study's touches at k = 0.10 (research/es_book_levels_2026-12-06, 62 SPY sessions,
Data/research/es_book_levels/events_outcomes_k010.parquet), REAL and PLACEBO sets. These are the days that
produced the "TA + options + ES wall" lead, so nothing here confirms it.

Trade per event (decision at the touch bar's close, SPY prices; ES levels converted with the event's ratio):
  side     fade: approach from below (s=+1) -> short; from above -> long
  stop     the level +/- 0.10 ATR (past the level), hit when a 1-minute bar trades through it
  target   0.15 ATR (the study's outcome distance) and 0.30 ATR from the entry close, in the fade direction
  time     15:45 ET exit if neither
  P&L      SPY points at the exit bar's close; SPY 0DTE first-out-of-the-money option (put for a short, call for
           a long) from Alpaca 1-minute option bars: fill = open of the first bar starting at/after the decision
           (within 3 minutes), half a cent of spread per side and $0.65 per contract each way
Variant "study race" (k_target = "race"): the ES study's own outcome traded as is, close-based with wick
tolerance: target = a close 0.15 ATR back on the approach side of the level, stop = a close 0.15 ATR through it,
30-minute limit. This is the statistic the Level Replay page shows, converted into option P&L.
Baseline: gambler's ruin, d_stop / (d_stop + d_target) from the entry close.
Stats: means with 95% ranges clustered by session.
"""
from __future__ import annotations

import json
import math
import sys
import time as _time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
DATA = REPO / "Data" / "research" / "es_book_levels"
CACHE = REPO / "Data" / "research" / "level_confluence_trades" / "spy_option_bars"
ET = "America/New_York"
K_STOP, TARGETS, HALF_SPREAD, FEE = 0.10, (0.15, 0.30), 0.005, 0.65


def spy_bars(session: str) -> pd.DataFrame:
    d = pd.read_parquet(DATA / "minute_bars" / f"{session}.parquet")
    d = d[d.symbol == "SPY"].copy()
    d.index = pd.to_datetime(d["ts"], utc=True).dt.tz_convert(ET)
    return d.sort_index()[["open", "high", "low", "close"]].between_time("09:30", "15:59")


def option_bars(occ: str, session: str, client) -> pd.DataFrame:
    path = CACHE / session / f"{occ}.parquet"
    if not path.exists():
        rows, token = [], None
        while True:
            params = {"symbols": occ, "timeframe": "1Min", "start": f"{session}T13:00:00Z",
                      "end": f"{session}T21:30:00Z", "limit": 10000}
            if token:
                params["page_token"] = token
            for attempt in range(4):
                try:
                    resp = client._request("GET", client._data_base + "/v1beta1/options/bars", params=params)
                    break
                except Exception:  # noqa: BLE001 - transient HTTP: back off, then re-raise
                    if attempt == 3:
                        raise
                    _time.sleep(2 ** attempt)
            rows += (resp.get("bars") or {}).get(occ) or []
            token = resp.get("next_page_token")
            if not token:
                break
        df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "n", "vw"])
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df["t"], utc=True).dt.tz_convert(ET)
    return df.sort_index()


def fill(ob: pd.DataFrame, at: pd.Timestamp) -> float | None:
    """Open of the first option bar starting at/after ``at`` (the decision), within 3 minutes."""
    after = ob[(ob.index >= at) & (ob.index <= at + pd.Timedelta(minutes=3))]
    return None if after.empty else float(after["o"].iloc[0])


def race(bars: pd.DataFrame, t: pd.Timestamp, entry: float, side: int, stop: float, target: float):
    """side +1 long / -1 short. Returns (reason, exit_bar_start, exit_close)."""
    after = bars[bars.index >= t]                 # bars starting at/after the decision (touch bar end)
    for ts, b in after.iterrows():
        stop_hit = b.low <= stop if side > 0 else b.high >= stop
        tgt_hit = b.high >= target if side > 0 else b.low <= target
        if stop_hit:
            return "stop", ts, float(b.close)
        if tgt_hit:
            return "target", ts, float(b.close)
        if (ts + pd.Timedelta(minutes=1)).strftime("%H:%M") >= "15:45":
            return "time", ts, float(b.close)
    last = after.index[-1] if len(after) else t
    return "time", last, float(after["close"].iloc[-1]) if len(after) else entry


def race_close(bars: pd.DataFrame, t: pd.Timestamp, side: int, L: float, D: float, horizon: int = 30):
    """The study's race: first CLOSE >= D back (target) or >= D through (stop), within ``horizon`` bars."""
    after = bars[bars.index >= t].head(horizon)
    for ts, b in after.iterrows():
        back = (b.close >= L + D) if side > 0 else (b.close <= L - D)
        through = (b.close <= L - D) if side > 0 else (b.close >= L + D)
        if back:
            return "target", ts, float(b.close)
        if through:
            return "stop", ts, float(b.close)
    return "time", after.index[-1], float(after["close"].iloc[-1])


def combo(r) -> str:
    if r["set"] == "PLACEBO":
        return "placebo price"
    parts = [p for p, on in (("TA", r.mu_ta > 0), ("OPT", r.mu_opt > 0), ("wall", r.mu_book > 0)) if on]
    return " + ".join(parts) if parts else "none"


def main() -> None:
    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient
    from strategies.level_fade_shadow.pricing import first_otm, occ as occ_symbol
    client = AlpacaOptionsClient()
    ev = pd.read_parquet(DATA / "events_outcomes_k010.parquet")
    rows = []
    bars_cache: dict[str, pd.DataFrame] = {}
    for r in ev.to_dict("records"):
        s = r["session"]
        if s not in bars_cache:
            bars_cache[s] = spy_bars(s)
        bars = bars_cache[s]
        t = pd.Timestamp(r["bar_end"], tz="UTC").tz_convert(ET)
        touch_bar = bars[bars.index == t - pd.Timedelta(minutes=1)]
        if touch_bar.empty:
            continue
        entry = float(touch_bar["close"].iloc[0])
        ratio, atr = float(r["ratio"]), float(r["atr_es"]) / float(r["ratio"])
        L = float(r["L"]) / ratio
        side = -int(r["s"])                        # fade: from below -> short
        stop = L + int(r["s"]) * K_STOP * atr
        cp = "C" if side > 0 else "P"
        occ = occ_symbol("SPY", pd.Timestamp(s).date(), cp, first_otm(entry, cp, 1.0))
        ob = option_bars(occ, s, client)
        opt_in = fill(ob, t)
        base = {"session": s, "t": t.strftime("%H:%M"), "set": r["set"], "combo": combo(pd.Series(r)),
                "layers": r["layers"], "wall": bool(r["wall"]), "S": r["S"], "chop": r["chop"],
                "type": r["type"], "side": "long" if side > 0 else "short", "entry": entry, "L": L, "atr": atr,
                "study_outcome": r["outcome"], "occ": occ, "opt_in": opt_in}
        D = max(0.15, 1.5 * float(r["k"])) * atr
        for k in (*TARGETS, "race"):
            if k == "race":
                d_stop, d_tgt = abs(entry - (L - side * D)), abs((L + side * D) - entry)
                reason, xts, xclose = race_close(bars, t, side, L, D)
            else:
                target = entry + side * k * atr
                d_stop, d_tgt = abs(entry - stop), abs(target - entry)
                reason, xts, xclose = race(bars, t, entry, side, stop, target)
            opt_out = fill(ob, xts + pd.Timedelta(minutes=1))
            ret = None
            if opt_in and opt_out is not None and opt_in > 0:
                cost = (opt_in + HALF_SPREAD) * 100 + FEE
                ret = ((max(opt_out - HALF_SPREAD, 0.0)) * 100 - FEE - cost) / cost
            rows.append({**base, "k_target": k, "reason": reason, "pts": (xclose - entry) * side,
                         "pts_atr": (xclose - entry) * side / atr, "rw_p": d_stop / (d_stop + d_tgt),
                         "hit": reason == "target", "minutes": (xts + pd.Timedelta(minutes=1) - t).total_seconds() / 60,
                         "opt_ret": ret})
    df = pd.DataFrame(rows)
    df["k_target"] = df["k_target"].astype(str)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "spy_trades.parquet")
    summary = summarize(df)
    (OUT / "spy_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print_tables(df)


def clustered(x: pd.Series, g: pd.Series) -> tuple[float, float, float, int, int]:
    x = x.dropna()
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan"), float("nan"), float("nan"), len(x), g.loc[x.index].nunique())
    r = x - x.mean()
    sums = r.groupby(g.loc[x.index]).sum()
    n, k = len(x), len(sums)
    se = math.sqrt((sums ** 2).sum() * k / (k - 1)) / n if k > 1 else float("nan")
    return float(x.mean()), float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se), n, k


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for k in (*TARGETS, "race"):
        d = df[df.k_target.astype(str) == str(k)]
        for c, g in d.groupby("combo"):
            ex = (g["hit"].astype(float) - g["rw_p"])[g.reason != "time"]
            out[f"{k}|{c}"] = {"events": len(g), "sessions": g.session.nunique(),
                               "target_rate": float(g.hit.mean()), "rw_baseline": float(g.rw_p.mean()),
                               "excess_ci": clustered(ex, g.session), "pts_atr_ci": clustered(g.pts_atr, g.session),
                               "opt_ret_ci": clustered(g.opt_ret, g.session)}
    return out


def print_tables(df: pd.DataFrame) -> None:
    order = ["TA", "OPT", "TA + OPT", "TA + wall", "OPT + wall", "TA + OPT + wall", "placebo price"]
    for k in (*TARGETS, "race"):
        d = df[df.k_target.astype(str) == str(k)]
        print(f"\n=== {'study race: close 0.15 ATR back vs 0.15 ATR through, 30 min' if k == 'race' else f'target {k} ATR, stop 0.10 ATR past the level'} ===")
        print(f"{'layers':18s} {'ev':>4s} {'days':>4s} {'target%':>8s} {'rw%':>5s} {'excess pp [95%]':>22s} "
              f"{'SPY pts/ATR %':>20s} {'0DTE option return [95%]':>28s}")
        for c in order + sorted(set(d.combo) - set(order)):
            g = d[d.combo == c]
            if g.empty:
                continue
            ex = clustered((g.hit.astype(float) - g.rw_p)[g.reason != "time"], g.session)
            pa = clustered(g.pts_atr, g.session)
            orr = clustered(g.opt_ret, g.session)
            print(f"{c:18s} {len(g):4d} {g.session.nunique():4d} {g.hit.mean() * 100:7.0f}% {g.rw_p.mean() * 100:4.0f}% "
                  f"{ex[0] * 100:+6.1f} [{ex[1] * 100:+5.1f},{ex[2] * 100:+5.1f}] "
                  f"{pa[0] * 100:+6.1f} [{pa[1] * 100:+5.1f},{pa[2] * 100:+5.1f}] "
                  f"{orr[0] * 100:+6.1f}% [{orr[1] * 100:+6.1f},{orr[2] * 100:+6.1f}] n={orr[3]}")


if __name__ == "__main__":
    main()
