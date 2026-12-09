"""How representative is IEX (venue V) of SPY trading, and where do large prints happen?
Descriptive, on whatever sessions of the downloaded SIP ticks are complete. No forward returns are used.
Per-minute signed flow: Lee-Ready against the consolidated NBBO (01's minute_features) on every 10th session,
computed on all trades and on IEX trades only.
    .venv/bin/python research/order_flow_2026-12-02/05_venue_representativeness.py
"""
import importlib.util, json
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TICKS = ROOT / "Data" / "research" / "sip_ticks" / "SPY"
spec = importlib.util.spec_from_file_location("f", HERE / "01_l1_flow_feasibility.py")
f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)

days = sorted(p.name[:10] for p in TICKS.glob("*_trades.parquet") if (TICKS / f"{p.name[:10]}_quotes.parquet").exists())
vol, dol = {}, {}
big = {k: [] for k in (1e6, 1e7, 5e7)}
flows = []
for i, d in enumerate(days):
    t = pd.read_parquet(TICKS / f"{d}_trades.parquet", columns=["t", "p", "s", "x", "c"])
    n = t.p * t.s
    for x, v in t.groupby("x").s.sum().items(): vol[x] = vol.get(x, 0) + v
    for x, v in n.groupby(t.x).sum().items(): dol[x] = dol.get(x, 0) + v
    for k in big:
        b = t[n >= k]
        big[k].append(pd.DataFrame({"session": d, "x": b.x, "usd": b.p * b.s, "c": b.c}))
    if i % 10 == 0:
        q = pd.read_parquet(TICKS / f"{d}_quotes.parquet", columns=["t", "bp", "bs", "ap", "as"])
        a, _ = f.minute_features(q, t[["t", "p", "s", "c"]], date.fromisoformat(d))
        v, _ = f.minute_features(q, t[t.x == "V"][["t", "p", "s", "c"]], date.fromisoformat(d))
        flows.append({"session": d, "volume_rho": a.vol_1.corr(v.vol_1, method="spearman"),
                      "signed1_rho": a.sv_1.corr(v.sv_1, method="spearman"),
                      "signed10_rho": a.sv_10.corr(v.sv_10, method="spearman"),
                      "sign_agree10": float((np.sign(a.sv_10) == np.sign(v.sv_10))[a.sv_10.notna()].mean())})
tv, td = sum(vol.values()), sum(dol.values())
share = pd.DataFrame({"share_vol": pd.Series(vol) / tv, "dollar_share": pd.Series(dol) / td}).sort_values("share_vol", ascending=False)
print("sessions", len(days)); print((100 * share).round(2).head(8).to_string())
for k, parts in big.items():
    b = pd.concat(parts)
    print(f"\nprints >= ${k/1e6:.0f}M: {len(b):,} ({len(b)/len(days):.1f}/session); share of all dollars {100*b.usd.sum()/td:.1f}%")
    print("  by venue %:", (100 * b.x.value_counts(normalize=True)).round(1).head(6).to_dict())
    print("  top conditions:", b.c.value_counts().head(5).to_dict())
fl = pd.DataFrame(flows); print("\nIEX vs all-market per-minute flow, mean over", len(fl), "sessions"); print(fl.drop(columns="session").mean().round(3).to_string())
share.to_csv(HERE / "outputs" / "SPY_venue_share.csv"); fl.to_csv(HERE / "outputs" / "SPY_iex_flow_agreement.csv", index=False)
