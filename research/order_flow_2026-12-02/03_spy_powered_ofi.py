"""Powered test: does SPY Level-1 order flow predict the next 10 minutes, beyond the candle?

PRE-REGISTERED 2026-12-03 ~01:15 ET, before any of these sessions was fetched. Sections 4 and 6 of the
README found ofi_10 -> fwd_10 at +0.05 in two independent samples (SPY 2025, 10 sessions; QQQ Sep 2026,
21 sessions), each with MDE about 0.10, so neither could settle it. This run is sized to settle it.

SESSIONS: 160 SPY sessions drawn at random (seed 20261203) from every full trading day 2022-01-03..2026-09-30.
Early closes, the 10 exploratory SPY sessions of section 4, and everything from 2026-10-01 (sealed) are excluded.
Written to 03_spy_sessions.txt by `--write-sessions`. Per-session rho sd was 0.134 in section 4, so 160
sessions give 80% power at rho = 0.03 (MDE about 0.03).

DATA: Data/research/sip_ticks/SPY (scripts/research_data/fetch_sip_ticks.py): raw SIP trades + NBBO quotes,
regular session. Features are computed by minute_features() in 01_l1_flow_feasibility.py, unchanged, so the
definitions match sections 4 and 6 exactly.

HYPOTHESES (per-session Spearman, averaged; t and 95% CI across sessions):
  H1 primary   rho(ofi_10, fwd_10) > 0.
  H2           rho(ofi_10 residualised on ret_past_10, fwd_10) > 0   (beyond the candle).
  H3 secondary rho(sv_10, fwd_1) < 0 and rho(iso_sv_10, fwd_5) < 0   (short reversal of aggressive flow).
  Robustness, reported but not used to decide: fwd_skip10 (one-minute delay), each calendar year,
  time-of-day thirds, and the forward-10-minute bp spread by causal OFI z-score decile.

DECISION (fixed now):
  GO, meaning pull the full 2022-01..2026-09 SPY tick history and build an order-flow block as a retrain arm
    (spy.py minute grid, with the __perm null): H1 and H2 both have 95% CIs above 0, the H1 mean is
    >= +0.02, and H1 has the same sign in >= 4 of the 5 calendar years.
  NO-GO, meaning close minute-level OFI as a 10-minute model input (a powered null, MDE reported):
    anything else. Order flow then stays an execution and depth-of-book (recorder) question only.
  H3 informs the execution test only (do not chase a sweep); it cannot trigger GO.

    .venv/bin/python research/order_flow_2026-12-02/03_spy_powered_ofi.py --write-sessions
    .venv/bin/python research/order_flow_2026-12-02/03_spy_powered_ofi.py          # after the fetch completes
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("flow01", HERE / "01_l1_flow_feasibility.py")
flow01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flow01)
from core.calendar import is_early_close, is_trading_day  # noqa: E402

SYM, SEED, N_SESSIONS = "SPY", 20261203, 160
FIRST, LAST = date(2022, 1, 3), date(2026, 9, 30)
SESSIONS_FILE = HERE / "03_spy_sessions.txt"
TICKS = ROOT / "Data" / "research" / "sip_ticks" / SYM


def sessions() -> list[date]:
    excluded = set(flow01.SESSIONS)
    pool, d = [], FIRST
    while d <= LAST:
        if is_trading_day(d) and not is_early_close(d) and d not in excluded:
            pool.append(d)
        d += timedelta(days=1)
    return sorted(random.Random(SEED).sample(pool, N_SESSIONS))


def ci_row(df: pd.DataFrame, x: str, y: str, label: str) -> dict:
    r = flow01.spearman_by_day(df, x, y)
    se = r["mde_rho"] / stats.t.ppf(0.975, r["n_days"] - 1)
    return {"label": label, **r, "ci_lo": r["mean_rho"] - r["mde_rho"], "ci_hi": r["mean_rho"] + r["mde_rho"],
            "mde80": 2.8 * se}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-sessions", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args()
    if args.write_sessions:
        SESSIONS_FILE.write_text("\n".join(d.isoformat() for d in sessions()) + "\n")
        print(f"wrote {SESSIONS_FILE}")
        return
    days = sessions()
    if [d.isoformat() for d in days] != SESSIONS_FILE.read_text().split():
        raise SystemExit("session list differs from the pre-registered 03_spy_sessions.txt")
    missing = [d for d in days if not (TICKS / f"{d}_quotes.parquet").exists() or not (TICKS / f"{d}_trades.parquet").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} sessions not fetched yet (first {missing[0]}); run the fetcher to completion")
    frames, metas = [], []
    for d in days:
        q = pd.read_parquet(TICKS / f"{d}_quotes.parquet", columns=["t", "bp", "bs", "ap", "as"])
        t = pd.read_parquet(TICKS / f"{d}_trades.parquet", columns=["t", "p", "s", "c"])
        fr, meta = flow01.minute_features(q, t, d)
        frames.append(fr)
        metas.append(meta)
        del q, t
    df = pd.concat(frames, ignore_index=True)
    df["year"] = df["session"].str[:4]
    df["third"] = pd.cut(df["minute"], [-1, 129, 259, 389], labels=["open_third", "mid_third", "close_third"])
    df["ofi_10_resid"] = flow01.residual_on(df, "ofi_10", "ret_past_10")
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "SPY160_minute_flow.parquet", index=False)
    pd.DataFrame(metas).to_csv(args.out / "SPY160_session_meta.csv", index=False)

    rows = [ci_row(df, "ofi_1", "ret_1", "validity: ofi_1 vs same-minute return"),
            ci_row(df, "ofi_10", "fwd_10", "H1 primary"),
            ci_row(df, "ofi_10_resid", "fwd_10", "H2 beyond candle"),
            ci_row(df, "sv_10", "fwd_1", "H3a CVD -> 1 min"),
            ci_row(df, "iso_sv_10", "fwd_5", "H3b sweeps -> 5 min"),
            ci_row(df, "ofi_10", "fwd_skip10", "robust: 1-min delay"),
            ci_row(df, "ret_past_10", "fwd_10", "candle baseline")]
    by_year = [ci_row(g, "ofi_10", "fwd_10", f"H1 {y}") for y, g in df.groupby("year")]
    by_third = [ci_row(g, "ofi_10", "fwd_10", f"H1 {k}") for k, g in df.groupby("third", observed=True)]
    res = pd.DataFrame(rows + by_year + by_third)
    res.to_csv(args.out / "SPY160_hypotheses.csv", index=False)

    out = []
    for _, g in df.groupby("session"):
        g = g.copy()
        sd = g["ofi_1"].rolling(60, min_periods=30).std().shift(1)
        g["z"] = g["ofi_10"] / (sd * np.sqrt(10))
        out.append(g)
    z = pd.concat(out).dropna(subset=["z", "fwd_10"])
    z["dec"] = pd.qcut(z["z"], 10, labels=False)
    econ = z.groupby("dec").agg(n=("fwd_10", "size"), fwd10_bp=("fwd_10", lambda v: 1e4 * v.mean()),
                                skip10_bp=("fwd_skip10", lambda v: 1e4 * v.mean()))
    econ.to_csv(args.out / "SPY160_ofi_decile_fwd.csv")

    h1, h2 = res.iloc[1], res.iloc[2]
    year_pos = int((pd.DataFrame(by_year)["mean_rho"] > 0).sum())
    go = bool(h1["ci_lo"] > 0 and h2["ci_lo"] > 0 and h1["mean_rho"] >= 0.02 and year_pos >= 4)
    pd.set_option("display.width", 220)
    print(res[["label", "mean_rho", "ci_lo", "ci_hi", "t_days", "days_pos", "n_days", "mde80"]].round(4).to_string(index=False))
    print(econ.round(2).to_string())
    print(json.dumps({"decision": "GO" if go else "NO-GO", "h1_years_positive": year_pos,
                      "median_half_spread_bp": float(1e4 * (df["spread"] / 2 / df["mid_end"]).median())}))


if __name__ == "__main__":
    main()
