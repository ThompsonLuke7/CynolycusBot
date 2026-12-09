"""Pilot data checks: can Databento ES market-by-order (MBO) history answer the walls-at-levels question?

Data validity only. No forward returns and no level outcomes are computed, so the test design (README) can still
be fixed before any outcome is seen.

Input: Data/research/databento/GLBX.MDP3/mbo/ES.v.0/{day}.dbn.zst for each day in pilot_days.txt
(fetched by scripts/research_data/fetch_databento.py; window [00:00 UTC, 16:15 ET)).

Book rebuild follows Databento's limit-order-book example: Add inserts; Cancel subtracts its size (partial cancels
exist); Modify moves the order to its new price/size (an unknown order id is treated as an Add); Clear empties the
book; Trade/Fill/None leave it unchanged (the matching Cancel/Modify removes filled size). The book is read only
where the previous record carried F_LAST (end of an exchange event). Prices are fixed-point 1e-9.

Checks per session, regular session 09:30-16:00 ET sampled at every minute mark:
  C1 snapshot   file opens with a Clear + Adds flagged F_SNAPSHOT at 00:00 UTC.
  C2 integrity  crossed/locked marks; cancels/modifies of unknown orders; over-cancels; each trade's price has resting
                size on the side it hit (CME implied liquidity is not in MBO, so a small miss rate is possible).
  C3 reference  rebuilt best bid/ask vs Schwab-recorded /ES quotes (only 2026-12-03; the recorder began that day).
  C4 tracking   ES mid vs SPY mid at the same marks (SIP NBBO for June-September, Schwab Level-1 for 12-03):
                correlation of 1- and 5-minute returns, and the ES/SPY ratio.
  C5 reach      resting contracts by distance from mid (points), per side, out to and beyond 50 points.

Outputs (outputs/): pilot_checks.json, pilot_depth_profile.csv, book_minutes/{day}.parquet (every price level within
±60 points at each mark, kept for the study).

    .venv/bin/python research/es_book_levels_2026-12-06/01_pilot_checks.py
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import databento_dbn as dbn
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from core.calendar import session_close_time  # noqa: E402

ET = ZoneInfo("America/New_York")
MBO_DIR = ROOT / "Data" / "research" / "databento" / "GLBX.MDP3" / "mbo" / "ES.v.0"
SIP_DIR = ROOT / "Data" / "research" / "sip_ticks" / "SPY"
SCHWAB_DIR = ROOT / "Data" / "stream_recordings" / "schwab"
OUT = HERE / "outputs"
SCALE, TICK = dbn.FIXED_PRICE_SCALE, 0.25
BAND = 60.0                                   # points kept in book_minutes
BINS = [0, 1, 5, 10, 25, 50, BAND]            # distance-from-mid bins (points) for C5
F_LAST, F_SNAPSHOT = dbn.F_LAST, dbn.F_SNAPSHOT


def minute_marks(day: date) -> np.ndarray:
    """UTC ns of every minute mark 09:30..close ET inclusive."""
    start = datetime.combine(day, time(9, 30), ET)
    close = datetime.combine(day, session_close_time(day), ET)
    marks = pd.date_range(start, close, freq="1min")
    return marks.tz_convert("UTC").asi8.astype(np.int64)


def rebuild(path: Path, marks: np.ndarray, snap=None, trades: list | None = None) -> tuple[dict, list[dict]]:
    """Replay one session's MBO file; snapshot the book at each mark (default `_snapshot`). Returns (stats, snapshots)."""
    snap = snap or _snapshot  # `trades`, if given, receives (ts_recv, price, size, side) for every Trade record
    store = db.DBNStore.from_file(path)
    iid_expected = int(store.metadata.mappings[store.metadata.symbols[0]][0]["symbol"])
    orders: dict[int, list] = {}
    book = {b"B": defaultdict(int), b"A": defaultdict(int)}
    st = Counter({k: 0 for k in ("other_instrument", "bad_price_or_side", "cancel_unknown", "over_cancel",
                                 "modify_unknown_as_add", "clears_after_open", "rth_trades_no_resting")})
    snaps, mi, consistent, first_records = [], 0, True, []
    rth0, rth1 = int(marks[0]), int(marks[-1])

    for chunk in store.to_ndarray(count=2_000_000):
        cols = (chunk["ts_recv"].tolist(), chunk["action"].tolist(), chunk["side"].tolist(),
                chunk["price"].tolist(), chunk["size"].tolist(), chunk["flags"].tolist(),
                chunk["order_id"].tolist(), chunk["instrument_id"].tolist())
        for ts, act, side, px, sz, fl, oid, iid in zip(*cols):
            while mi < len(marks) and ts >= marks[mi] and consistent:
                snaps.append(snap(book, int(marks[mi]), ts))
                mi += 1
            if len(first_records) < 3:
                first_records.append((ts, act.decode(), fl))
            st["records"] += 1
            st[f"action_{act.decode()}"] += 1
            if iid != iid_expected:
                st["other_instrument"] += 1
                continue
            if fl & F_SNAPSHOT:
                st["snapshot_records"] += 1
            if act == b"R":
                orders.clear()
                book[b"B"].clear()
                book[b"A"].clear()
                st["clears_after_open"] += ts > rth0
            elif act in (b"A", b"C", b"M"):
                if px == dbn.UNDEF_PRICE or side not in book:
                    st["bad_price_or_side"] += 1
                elif act == b"A":
                    orders[oid] = [side, px, sz]
                    book[side][px] += sz
                elif act == b"C":
                    o = orders.get(oid)
                    if o is None:
                        st["cancel_unknown"] += 1
                    else:
                        cut = min(sz, o[2])
                        st["over_cancel"] += sz > o[2]
                        _sub(book[o[0]], o[1], cut)
                        o[2] -= cut
                        if o[2] == 0:
                            del orders[oid]
                else:  # Modify
                    o = orders.get(oid)
                    if o is None:
                        st["modify_unknown_as_add"] += 1
                    else:
                        _sub(book[o[0]], o[1], o[2])
                    orders[oid] = [side, px, sz]
                    book[side][px] += sz
            elif act == b"T":
                if trades is not None:
                    trades.append((ts, px, sz, side))
                if rth0 <= ts <= rth1 and side in book:
                    hit = b"A" if side == b"B" else b"B"   # buyer-initiated trades take resting asks
                    st["rth_trades"] += 1
                    st["rth_trades_no_resting"] += book[hit].get(px, 0) <= 0
            consistent = bool(fl & F_LAST)
    st["marks_missed"] = len(marks) - mi
    st["first_records"] = [(datetime.fromtimestamp(t / 1e9, timezone.utc).isoformat(), a, f) for t, a, f in first_records]
    st["instrument_id"] = iid_expected
    return dict(st), snaps


def _sub(levels: dict, px: int, sz: int) -> None:
    left = levels.get(px, 0) - sz
    if left > 0:
        levels[px] = left
    else:
        levels.pop(px, None)


def _snapshot(book: dict, mark: int, ts: int) -> dict:
    bids, asks = book[b"B"], book[b"A"]
    bb, ba = max(bids) / SCALE, min(asks) / SCALE
    mid = (bb + ba) / 2
    out = {"mark": mark, "lag_us": (ts - mark) / 1e3, "bb": bb, "ba": ba, "mid": mid, "levels": []}
    for side, levels in (("B", bids), ("A", asks)):
        prices = np.fromiter(levels.keys(), dtype=np.int64, count=len(levels)) / SCALE
        sizes = np.fromiter(levels.values(), dtype=np.int64, count=len(levels))
        dist = np.abs(prices - mid)
        keep = dist <= BAND
        out["levels"] += [(side, p, int(s)) for p, s in zip(prices[keep], sizes[keep])]
        out[f"{side}_beyond_band"] = int(sizes[~keep].sum())
        out[f"{side}_max_dist"] = float(dist.max()) if len(dist) else 0.0
    return out


def schwab_l1(day: date, service: str, key: str, marks: np.ndarray) -> pd.DataFrame:
    """Last recorded Schwab bid/ask at or before each mark (fields forward-filled; messages carry changes only)."""
    path = SCHWAB_DIR / day.isoformat() / f"{service}.jsonl.gz"
    rows, bid, ask = [], None, None
    with gzip.open(path, "rt") as fh:
        for line in fh:
            m = json.loads(line)
            for c in m.get("content", []):
                if c.get("key") == key:
                    bid, ask = c.get("BID_PRICE", bid), c.get("ASK_PRICE", ask)
                    if bid and ask:
                        rows.append((m["timestamp"] * 1_000_000, bid, ask))
    q = pd.DataFrame(rows, columns=["t", "bid", "ask"])
    return _asof(q["t"].to_numpy(np.int64), q[["bid", "ask"]].to_numpy(float), marks)


def sip_spy(day: date, marks: np.ndarray) -> pd.DataFrame:
    q = pd.read_parquet(SIP_DIR / f"{day.isoformat()}_quotes.parquet", columns=["t", "bp", "ap"])
    q = q[(q.bp > 0) & (q.ap >= q.bp)]
    return _asof(q["t"].astype("int64").to_numpy(), q[["bp", "ap"]].to_numpy(float), marks)


def _asof(t: np.ndarray, vals: np.ndarray, marks: np.ndarray) -> pd.DataFrame:
    i = np.searchsorted(t, marks, side="right") - 1
    ok = i >= 0
    out = np.full((len(marks), 2), np.nan)
    out[ok] = vals[i[ok]]
    return pd.DataFrame({"mark": marks, "bid": out[:, 0], "ask": out[:, 1]})


def check_day(day: date) -> tuple[dict, pd.DataFrame]:
    marks = minute_marks(day)
    stats, snaps = rebuild(MBO_DIR / f"{day.isoformat()}.dbn.zst", marks)
    es = pd.DataFrame([{k: v for k, v in s.items() if k != "levels"} for s in snaps])
    res = {"session": day.isoformat(), **stats}

    # C2 integrity at the marks
    res["marks_crossed_or_locked"] = int((es.ba <= es.bb).sum())
    res["spread_ticks_median"] = float(((es.ba - es.bb) / TICK).median())
    res["spread_ticks_max"] = float(((es.ba - es.bb) / TICK).max())
    res["snapshot_lag_us_p99"] = float(es.lag_us.quantile(0.99))
    res["rth_trade_no_resting_pct"] = round(100 * stats.get("rth_trades_no_resting", 0) / max(1, stats.get("rth_trades", 1)), 3)

    # C3 reference (Schwab /ES), only where recorded
    if (SCHWAB_DIR / day.isoformat() / "LEVELONE_FUTURES.jsonl.gz").exists():
        sw = schwab_l1(day, "LEVELONE_FUTURES", "/ES", marks).set_index("mark")
        j = es.set_index("mark").join(sw, how="inner").dropna()
        res["schwab_marks"] = len(j)
        res["schwab_bbo_exact_pct"] = round(100 * float(((j.bb == j.bid) & (j.ba == j.ask)).mean()), 1)
        mid_diff = ((j.bb + j.ba) / 2 - (j.bid + j.ask) / 2).abs() / TICK
        res["schwab_mid_within_1tick_pct"] = round(100 * float((mid_diff <= 1).mean()), 1)
        res["schwab_mid_diff_ticks_max"] = float(mid_diff.max())

    # C4 tracking vs SPY
    spy = schwab_l1(day, "LEVELONE_EQUITIES", "SPY", marks) if day >= date(2026, 12, 3) else sip_spy(day, marks)
    res["spy_source"] = "schwab_l1" if day >= date(2026, 12, 3) else "sip_nbbo"
    j = es.set_index("mark").join(spy.set_index("mark"), how="inner").dropna()
    es_mid, spy_mid = j["mid"], (j["bid"] + j["ask"]) / 2
    for k in (1, 5):
        r_es, r_spy = np.log(es_mid).diff(k).dropna(), np.log(spy_mid).diff(k).dropna()
        res[f"corr_ret_{k}m"] = round(float(np.corrcoef(r_es, r_spy)[0, 1]), 3)
    ratio = es_mid / spy_mid
    res.update(ratio_mean=round(float(ratio.mean()), 4), ratio_sd=round(float(ratio.std()), 5),
               ratio_min=round(float(ratio.min()), 4), ratio_max=round(float(ratio.max()), 4))

    # C5 reach + book_minutes
    rows = [(s["mark"], side, p, sz, abs(p - s["mid"])) for s in snaps for side, p, sz in s["levels"]]
    lv = pd.DataFrame(rows, columns=["mark", "side", "price", "size", "dist"])
    lv.insert(0, "session", day.isoformat())
    (OUT / "book_minutes").mkdir(parents=True, exist_ok=True)
    lv.to_parquet(OUT / "book_minutes" / f"{day.isoformat()}.parquet", index=False)
    lv["bin"] = pd.cut(lv.dist, BINS, right=False, include_lowest=True)
    prof = (lv.groupby(["mark", "side", "bin"], observed=False)["size"].sum()
            .groupby(["side", "bin"], observed=False).median().rename("median_contracts").reset_index())
    prof.insert(0, "session", day.isoformat())
    for side in ("B", "A"):
        res[f"{side}_marks_with_size_past_50pts_pct"] = round(100 * float(
            (lv[(lv.side == side) & (lv.dist >= 50)].groupby("mark")["size"].sum() > 0)
            .reindex(es.mark, fill_value=False).mean()), 1)
        res[f"{side}_max_dist_median_pts"] = float(es[f"{side}_max_dist"].median())
        res[f"{side}_beyond_60pts_median_contracts"] = float(es[f"{side}_beyond_band"].median())
    near = lv[lv.dist <= 50]
    big = near.loc[near.groupby("mark")["size"].idxmax()]
    med = near.groupby("mark")["size"].median()
    res["largest_level_within_50pts_median_contracts"] = float(big["size"].median())
    res["largest_level_vs_median_level_x"] = round(float((big.set_index("mark")["size"] / med).median()), 1)
    res["levels_within_50pts_per_side_median"] = float(near.groupby(["mark", "side"]).size().median())
    return res, prof


def main() -> None:
    days = [date.fromisoformat(x) for x in (HERE / "pilot_days.txt").read_text().split()]
    OUT.mkdir(exist_ok=True)
    results, profiles = [], []
    for d in days:
        r, p = check_day(d)
        results.append(r)
        profiles.append(p)
        print(json.dumps({k: v for k, v in r.items() if not k.startswith("action_")}, default=str))
    (OUT / "pilot_checks.json").write_text(json.dumps(results, indent=1, default=str))
    pd.concat(profiles).to_csv(OUT / "pilot_depth_profile.csv", index=False)


if __name__ == "__main__":
    main()
