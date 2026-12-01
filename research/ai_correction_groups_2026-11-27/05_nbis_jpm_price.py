import pandas as pd, numpy as np
def load(t):
    d = pd.read_parquet(f"Data/shared/bars/1d/{t}.parquet")
    d.index = pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    return d[~d.index.duplicated(keep="last")].sort_index().loc["2026-07-01":]
N, Q, J, X = load("NBIS"), load("QQQ"), load("JPM"), load("XLF")
r = pd.DataFrame({"NBIS": N.close.pct_change(), "QQQ": Q.close.pct_change(), "JPM": J.close.pct_change(), "XLF": X.close.pct_change()}).dropna()
def capture(a, b, lo, hi):
    w = r.loc[lo:hi]; up, dn = w[b] > 0, w[b] < 0
    return {"days": len(w), "ret_a": round(float((1 + w[a]).prod() - 1), 3), "ret_b": round(float((1 + w[b]).prod() - 1), 3),
            "up_capture": round(float(w.loc[up, a].mean() / w.loc[up, b].mean()), 2),
            "down_capture": round(float(w.loc[dn, a].mean() / w.loc[dn, b].mean()), 2)}
for lo, hi in [("2026-07-01", "2026-08-31"), ("2026-09-04", "2026-10-06"), ("2026-10-07", "2026-11-20")]:
    print(f"NBIS vs QQQ {lo}..{hi}:", capture("NBIS", "QQQ", lo, hi))
# swing highs (resistance tests) Aug-Oct: local maxima of the daily high over +-5 sessions
h = N.high.loc["2026-08-01":"2026-10-31"]
piv = h[(h == h.rolling(11, center=True).max())]
print("\nNBIS swing highs Aug-Oct (date, high, close that day):")
for d, v in piv.items():
    print(f"  {d:%m-%d}  high {v:.2f}  close {N.close[d]:.2f}")
print(f"NBIS close 10-06 {N.close['2026-10-06']:.2f}  11-20 {N.close['2026-11-20']:.2f}  ({N.close['2026-11-20']/N.close['2026-10-06']-1:+.1%})")
for lo, hi in [("2026-09-04", "2026-10-06"), ("2026-10-07", "2026-11-20"), ("2026-11-04", "2026-11-25")]:
    print(f"JPM vs QQQ {lo}..{hi}:", capture("JPM", "QQQ", lo, hi), " XLF ret", round(float((1 + r.loc[lo:hi, 'XLF']).prod() - 1), 3))
print("60d corr JPM~QQQ to 10-06: %.2f ; 10-07..11-25: %.2f" % (r.loc["2026-07-07":"2026-10-06", ["JPM","QQQ"]].corr().iloc[0,1], r.loc["2026-10-07":"2026-11-25", ["JPM","QQQ"]].corr().iloc[0,1]))
