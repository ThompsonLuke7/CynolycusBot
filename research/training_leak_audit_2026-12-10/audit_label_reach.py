"""How far ahead does each pivot-style label look, against each unit's fold embargo?

A walk-forward fold trains on rows up to `embargo_sessions` before the test block. If a row's label needs
prices further ahead than that, the last training rows' labels contain test-period prices (an overlap leak
that inflates validation scores and steers model / threshold choice; it is not a feature leak).

Test: build the labels on bars that stop at a session close and on all bars; the earliest row whose label
differs is as far back as the unseen future reaches. Reach = sessions from that row to the cut, plus one (a row
on the cut's own session counts as 1). Labels with a fixed horizon (momentum L2/L1 20 sessions, SPY post-entry 40 minutes,
30m replay 26 bars) need no test.

    PYTHONPATH=. .venv/bin/python research/training_leak_audit_2026-12-10/audit_label_reach.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"


def reach(full: pd.DataFrame, part: pd.DataFrame, cols: list[str], sessions: pd.Series) -> dict:
    """Per label column: how many sessions ahead the furthest-reaching row needed (0 = no row changed)."""
    out = {}
    idx = part.index.intersection(full.index)
    last_sess = sessions.loc[idx].max()
    sess_rank = {s: i for i, s in enumerate(sorted(sessions.loc[idx].unique()))}
    for c in cols:
        a = pd.to_numeric(part.loc[idx, c], errors="coerce")
        b = pd.to_numeric(full.loc[idx, c], errors="coerce")
        diff = ~((a == b) | (a.isna() & b.isna()))
        if not diff.any():
            out[c] = 0
            continue
        first = diff[diff].index.min()
        # the row k sessions before the cut needed data after it: at least k + 1 sessions ahead
        out[c] = sess_rank[last_sess] - sess_rank[sessions.loc[first]] + 1
    return out


def sessions_of(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(index.tz_convert(NY).normalize().tz_localize(None), index=index)


def spy_reach(n_cuts: int) -> pd.DataFrame:
    from strategies.spy_intraday.Features import minute_grid as mg

    spy = mg.regular_session(mg.load_minutes(mg.IEX_DIR, "SPY"))
    days = sorted(spy["session"].unique())[-260:]
    spy = spy[spy["session"].isin(set(days))]
    bars = mg.phase_bars(spy, 0)
    full = mg.pivot_labels(bars)
    cols = ["long_swing_label", "short_swing_label", "mfe_up_atr", "mfe_down_atr"]
    sess = sessions_of(full.index)
    cut_days = days[40:-15][:: max(1, len(days[40:-15]) // n_cuts)][:n_cuts]
    rows = []
    for d in cut_days:
        part_bars = bars[sessions_of(bars.index) <= pd.Timestamp(d)]
        part = mg.pivot_labels(part_bars)
        rows.append({"cut": str(d), **reach(full, part, cols, sess)})
    return pd.DataFrame(rows)


def swing30_reach(tickers: list[str], n_cuts: int) -> pd.DataFrame:
    from strategies.multi_ticker_swing.labels.build_labels import build_ticker_labels

    proc = Path("Data/research/swing_30m_wide_20261203/processed_30m")
    rows = []
    for t in tickers:
        f = pd.read_parquet(proc / f"{t}_features.parquet")
        f.index = pd.to_datetime(f.index, utc=True)
        f = f.sort_index()
        f = f[f.index >= f.index.max() - pd.Timedelta(days=500)]
        full = build_ticker_labels(t, f)
        cols = [c for c in ("target", "soft_long_label", "soft_short_label") if c in full.columns]
        sess = sessions_of(full.index)
        days = sorted(sess.unique())
        for d in days[60:-20][:: max(1, len(days[60:-20]) // n_cuts)][:n_cuts]:
            part = build_ticker_labels(t, f[sess.reindex(f.index) <= d])
            rows.append({"ticker": t, "cut": str(pd.Timestamp(d).date()), **reach(full, part, cols, sess)})
    return pd.DataFrame(rows)


def htf_piv_reach(securities: list[str], n_cuts: int) -> pd.DataFrame:
    from strategies.momentum_expansion.ablation import build_1h_clock as b1c
    from strategies.momentum_expansion.ablation.stage2_labels import ticker_forward

    b1c._init_worker(b1c.WORK)
    cal = b1c._CAL
    rows = []
    for s in securities:
        b4 = pd.read_parquet(b1c.WORK / "bars_4h" / f"{s}.parquet")
        b4 = b4[b4.index >= b4.index.max() - pd.Timedelta(days=700)]
        full = ticker_forward(b4[b1c.OHLCV], cal, (1,))[["piv_long"]]
        sess = pd.Series(pd.to_datetime(b4["session_date"]).to_numpy(), index=b4.index)
        days = sorted(sess.unique())
        for d in days[60:-25][:: max(1, len(days[60:-25]) // n_cuts)][:n_cuts]:
            part = ticker_forward(b4.loc[(sess <= d).to_numpy(), b1c.OHLCV], cal, (1,))[["piv_long"]]
            rows.append({"security": s, "cut": str(pd.Timestamp(d).date()), **reach(full, part, ["piv_long"], sess)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cuts", type=int, default=20)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    embargo = {"spy_daytrader": 2, "swing_30m": 4, "momentum_htf_1h": 21}
    res = {}
    for name, fn in (("spy_daytrader", lambda: spy_reach(args.cuts)),
                     ("swing_30m", lambda: swing30_reach(["AAPL", "NVDA", "XLE", "SOFI", "MARA", "COST"], args.cuts // 4)),
                     ("momentum_htf_1h", lambda: htf_piv_reach(["AAPL", "NVDA", "XOM", "AMD", "F", "PLTR"], args.cuts // 4))):
        t = fn()
        t.to_csv(args.out / f"label_reach_{name}.csv", index=False)
        cols = [c for c in t.columns if c not in ("cut", "ticker", "security")]
        res[name] = {"embargo_sessions": embargo[name], "cuts": int(len(t)),
                     **{c: {"median": float(t[c].median()), "p90": float(t[c].quantile(0.9)), "max": int(t[c].max()),
                            "share_over_embargo": float((t[c] > embargo[name]).mean())} for c in cols}}
        print(name, json.dumps(res[name]), flush=True)
    (args.out / "label_reach_summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
