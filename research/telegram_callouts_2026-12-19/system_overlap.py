"""Exploratory: did any CynolycusBot module signal the same underlying and direction as a PrimeOption alert,
at or before the alert (free-channel post time), on the same day? Window = decision archive coverage
(2026-11-17..2026-12-18) plus intraday-structure modeled setups (which go back further).

Direction: call -> long, put -> short. Index roots map to ETFs (SPXW/SPX/XSP -> SPY, NDXP/NDX -> QQQ).
* spy_day_trader: latest 5-min decision at or before the alert that day (long / short / flat).
* multi_ticker_swing_30m: a selected row for the ticker that day at or before the alert, same side.
* intraday_structure: a modeled setup on the ticker that day, same direction, entry at or before the alert
  ("before") or within 60 minutes after ("after").
* long-only swing modules (meta_ranker, momentum_expansion, multi_ticker_swing_htf, dealer_ranker): a
  selected/entry/target row for the ticker in the 7 calendar days up to the alert (calls only).
Outcomes compared: E0 (follow their exits) and E1 (flat 15:45) from the exit-rule test.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.decision_state_archive import load_decision_state  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ETF = {"SPXW": "SPY", "SPX": "SPY", "XSP": "SPY", "NDXP": "QQQ", "NDX": "QQQ"}
ET = "America/New_York"
START, END = "2026-11-17", "2026-12-18"


def main() -> None:
    s = pd.read_json(HERE / "run_04_seen" / "ideas_settled.jsonl", lines=True, convert_dates=False)
    e = pd.read_json(HERE / "run_04_seen" / "exits_ideas.jsonl", lines=True, convert_dates=False)
    s = s.merge(e[["idea_id", "E0_mid", "E1_mid", "E1_cons"]], on="idea_id")
    s["day"] = pd.to_datetime(s.day).dt.date.astype(str)
    s = s[(s.day >= START) & (s.day <= END)].copy()
    s["u"] = s.root.map(lambda r: ETF.get(r, r))
    s["dir"] = s.right.map({"C": "long", "P": "short"})
    s["t_alert"] = pd.to_datetime(s.seen, utc=True)

    cols = ["module", "decision_ts", "ticker", "side", "selected", "action"]
    d = load_decision_state(start=START, end=END, columns=cols)
    d["decision_ts"] = pd.to_datetime(d.decision_ts, utc=True)
    d["day"] = d.decision_ts.dt.tz_convert(ET).dt.date.astype(str)
    spy = d[d.module == "spy_day_trader"].sort_values("decision_ts")
    sw30 = d[(d.module == "multi_ticker_swing_30m") & d.selected.fillna(False).astype(bool)]
    longs = d[d.module.isin(["meta_ranker", "momentum_expansion", "multi_ticker_swing_htf", "dealer_ranker"]) &
              (d.selected.fillna(False).astype(bool) | d.action.isin(["entry", "target"]))]
    scored = d.groupby("day").ticker.apply(set).to_dict()

    rows = [json.loads(x) for x in open(REPO / "Data/inference/intraday_structure/closed_setups.jsonl")]
    isx = pd.DataFrame([{"ticker": r["ticker"], "direction": r["direction"], "entry_time": r["entry_time"]} for r in rows])
    isx["entry_time"] = pd.to_datetime(isx.entry_time, utc=True)
    isx["day"] = isx.entry_time.dt.tz_convert(ET).dt.date.astype(str)

    out = []
    for r in s.itertuples():
        rec = {"idea_id": r.idea_id}
        rec["in_any_universe"] = r.u in scored.get(r.day, set())
        if r.u == "SPY":
            prior = spy[(spy.day == r.day) & (spy.decision_ts <= r.t_alert)]
            rec["spy_dt"] = prior.side.iloc[-1] if len(prior) else None
        x = sw30[(sw30.ticker == r.u) & (sw30.day == r.day) & (sw30.decision_ts <= r.t_alert)]
        rec["sw30_same"] = bool((x.side == r.dir).any())
        rec["sw30_opp"] = bool((x.side != r.dir).any())
        y = isx[(isx.ticker == r.u) & (isx.day == r.day) & (isx.direction == r.dir)]
        rec["isx_before"] = bool((y.entry_time <= r.t_alert).any())
        rec["isx_after60"] = bool(((y.entry_time > r.t_alert) & (y.entry_time <= r.t_alert + pd.Timedelta(minutes=60))).any())
        if r.dir == "long":
            z = longs[(longs.ticker == r.u) & (longs.decision_ts <= r.t_alert) &
                      (longs.decision_ts >= r.t_alert - pd.Timedelta(days=7))]
            rec["swing_long"] = sorted(z.module.unique())
        out.append(rec)
    o = s.merge(pd.DataFrame(out), on="idea_id")
    o["agree"] = (o.spy_dt == o.dir) | o.sw30_same | o.isx_before | o.swing_long.map(lambda v: bool(v) if isinstance(v, list) else False)
    o["disagree_spy"] = o.spy_dt.notna() & (o.spy_dt != "flat") & (o.spy_dt != o.dir)
    keep = ["idea_id", "day", "seen", "symbol", "u", "dir", "fmt", "text", "fill_mid", "E0_mid", "E1_mid", "E1_cons",
            "in_any_universe", "spy_dt", "sw30_same", "sw30_opp", "isx_before", "isx_after60", "swing_long", "agree", "disagree_spy"]
    o[keep].to_json(HERE / "system_overlap.jsonl", orient="records", lines=True, force_ascii=False)

    def g(m, label):
        x = o[m]
        return (f"{label:44s} n={len(x):4d}  E0 mean {x.E0_mid.mean():+6.1%} win {(x.E0_mid > 0).mean():.0%} | "
                f"E1 mean {x.E1_mid.mean():+6.1%} med {x.E1_mid.median():+6.1%} win {(x.E1_mid > 0).mean():.0%}")
    print(f"alerts {len(o)}; underlying scored by some module that day: {o.in_any_universe.mean():.0%}")
    print(g(o.agree, "any module agreed at/before alert"))
    print(g(~o.agree, "no module agreed"))
    print(g(o.u == "SPY", "SPY/SPX/XSP alerts"))
    for v in ["long", "short", "flat"]:
        print(g((o.u == "SPY") & (o.spy_dt == v), f"  SPY Day Trader was {v}") + f"  (calls {((o.u == 'SPY') & (o.spy_dt == v) & (o.dir == 'long')).sum()}, puts {((o.u == 'SPY') & (o.spy_dt == v) & (o.dir == 'short')).sum()})")
    print(g((o.u == "SPY") & (o.spy_dt == o.dir), "  SPY Day Trader same direction"))
    print(g(o.disagree_spy, "  SPY Day Trader opposite direction"))
    print(g(o.sw30_same, "swing 30m same side, same day"))
    print(g(o.isx_before, "intraday structure same dir, before alert"))
    print(g(o.isx_after60, "intraday structure same dir, within 60m after"))
    print(g(o.swing_long.map(lambda v: bool(v) if isinstance(v, list) else False), "long-only swing module picked it (7d)"))


if __name__ == "__main__":
    main()
