"""Pick older ES sessions to buy (Databento GLBX.MDP3 MBO) as an unseen holdout for the order-book tests.

Rule (fixed before any cost quote or download, 2026-12-08):
- Pool: full regular sessions 2023-04-03..2026-05-29. In this era SPY has a same-day expiry every day, and OPRA
  open interest can rebuild the options levels. Excluded: early closes, the 62 sessions already held
  (2026-06-12..2026-12-04), and the sealed window (not in the pool's date range anyway).
- Strata: 4 periods (2023-04..12, 2024, 2025, 2026-01..05) x tercile of the PRIOR session's VIX close
  (terciles over the pool). Ex-ante only; no day-type or outcome is used, so the day mix is whatever falls out.
- Order: shuffle each of the 12 cells with seed 20261208, then take one from each cell in turn (round robin).
  A budget cut anywhere in the list therefore keeps the strata balanced.

Output: candidate_days.txt (ordered) and outputs/candidate_days.csv (date, period, vix_prev, tercile, cell).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.calendar import is_early_close, is_trading_day

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SEED = 20261208
HELD = REPO / "Data" / "research" / "databento" / "manifest.jsonl"
VIX = REPO / "Data" / "research" / "day_type" / "raw" / "schwab_daily_indices_20261208.parquet"


def main() -> None:
    days = [d.date() for d in pd.bdate_range("2023-04-03", "2026-05-29")
            if is_trading_day(d.date()) and not is_early_close(d.date())]
    held = set(pd.read_json(HELD, lines=True)["session"].astype(str))
    days = [d for d in days if d.isoformat() not in held]

    v = pd.read_parquet(VIX)
    v = v[v.symbol == "$VIX"].assign(date=lambda x: pd.to_datetime(x["date"]).dt.date).set_index("date")["close"]
    v = v.sort_index()
    prev = {d: v[v.index < d].iloc[-1] for d in days}  # prior session's close only

    df = pd.DataFrame({"date": days, "vix_prev": [prev[d] for d in days]})
    df["period"] = pd.cut(pd.to_datetime(df["date"]), pd.to_datetime(["2023-01-01", "2024-01-01", "2025-01-01",
                                                                      "2026-01-01", "2027-01-01"]),
                          labels=["2023", "2024", "2025", "2026H1"], right=False).astype(str)
    df["tercile"] = pd.qcut(df["vix_prev"], 3, labels=["low", "mid", "high"]).astype(str)
    df["cell"] = df["period"] + "/" + df["tercile"]

    rng = np.random.default_rng(SEED)
    cells = {c: g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).to_dict("records")
             for c, g in sorted(df.groupby("cell"))}
    order: list[dict] = []
    while any(cells.values()):
        for c in sorted(cells):
            if cells[c]:
                order.append(cells[c].pop(0))
    out = pd.DataFrame(order)
    (HERE / "outputs").mkdir(exist_ok=True)
    out.to_csv(HERE / "outputs" / "candidate_days.csv", index=False)
    (HERE / "candidate_days.txt").write_text("".join(f"{d.isoformat()}\n" for d in out["date"]))
    print(f"pool {len(df)} sessions, 12 cells; VIX tercile edges "
          f"{df['vix_prev'].quantile([1/3, 2/3]).round(2).tolist()}")
    print(df.groupby(["period", "tercile"]).size().unstack())
    print("first 24:", ", ".join(d.isoformat() for d in out["date"][:24]))


if __name__ == "__main__":
    main()
