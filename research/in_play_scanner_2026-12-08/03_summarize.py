"""Summarize the opening-discovery base-rate replay (outputs/emissions.csv).

Excess = flagged name's same-side return (entry next minute open -> close) minus the
equal-weight mean of every other universe name over the same window and side.
Inference is clustered by day (one mean per session), because names flagged on the same
morning share the day's market move. MDE = 2.8 x SE (80% power, 5% two-sided).
Excludes 2026-12-08 (sealed window; described separately).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs"
COST = 0.0005  # ~5 bp round trip, liquid names (sensitivity only)


def day_clustered(e: pd.DataFrame, col: str) -> tuple[float, float, float, int]:
    daily = e.groupby("day")[col].mean()
    n = len(daily)
    mean = float(daily.mean())
    se = float(daily.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return mean, se, mean / se if se else float("nan"), n


def block(e: pd.DataFrame, label: str) -> list[str]:
    if e.empty:
        return [f"{label}: no rows"]
    m, se, t, n = day_clustered(e, "excess")
    mr, ser, tr, _ = day_clustered(e, "ret")
    top = e.ret.sort_values(ascending=False)
    k = max(1, int(len(e) * 0.05))
    return [
        f"{label}: {len(e)} flags over {n} sessions",
        f"  raw same-side return to close: mean {e.ret.mean()*100:+.2f}%, median {e.ret.median()*100:+.2f}%, "
        f"up {100*(e.ret > 0).mean():.0f}%; day-clustered mean {mr*100:+.2f}% (t {tr:.2f})",
        f"  vs same-moment control: mean excess {m*100:+.2f}% per trade (SE {se*100:.2f}, t {t:.2f}); "
        f"MDE ~{2.8*se*100:.2f}%; after 5 bp cost {(m-COST)*100:+.2f}%",
        f"  tails: >= +3% {100*(e.ret >= 0.03).mean():.1f}%, >= +5% {100*(e.ret >= 0.05).mean():.1f}%, "
        f"<= -3% {100*(e.ret <= -0.03).mean():.1f}%, <= -5% {100*(e.ret <= -0.05).mean():.1f}%",
        f"  best 5% of trades ({k}) sum {top.head(k).sum()*100:+.1f}% vs all {e.ret.sum()*100:+.1f}%; "
        f"mean max run-up to close {e.mfe.mean()*100:+.2f}%, mean max drawdown {e.mae.mean()*100:+.2f}%",
    ]


def main() -> None:
    e = pd.read_csv(OUT / "emissions.csv")
    caps = pd.read_csv(OUT / "caps.csv")
    e = e[e.day != "2026-12-08"]
    caps = caps[caps.day != "2026-12-08"]
    lines = [
        "Opening-discovery base rate, 2026-04-01..2026-05-14 (pre-seal), live rule with SIP volume",
        f"sessions {caps.day.nunique()}; cap of 60 reached on {int((caps.n_emitted >= 60).sum())} sessions; "
        f"median time the 60th flag fired {sorted(caps.last_emit_et.dropna())[len(caps)//2]}",
        "",
    ]
    lines += block(e, "ALL")
    for side in ("LONG", "SHORT"):
        lines += block(e[e.side == side], side)
    for trig in sorted(e.trigger.unique()):
        lines += block(e[e.trigger == trig], f"trigger={trig}")
    early = e[e.t < "09:45"]
    later = e[e.t >= "09:45"]
    lines += block(early, "flagged before 09:45")
    lines += block(later, "flagged 09:45 or later")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
