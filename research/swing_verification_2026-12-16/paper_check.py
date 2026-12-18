"""Aggregate decisions and exact decision-ID order links. No fuzzy time joins or return labels."""
import json
from pathlib import Path

import pandas as pd
from core.decision_state_archive import decision_orders, list_partitions
from scripts.decision_state.swing_watch import ET, ROOT, MODULES

END = "2026-12-16"
CASES = "MU AMD APP AAPL LLY WMT GE".split()


def run():
    x = pd.concat([pd.read_parquet(f) for m in MODULES for f in list_partitions(
        root=ROOT,module=m,end=END)],ignore_index=True)
    assert not x.duplicated(["module","run_id","ticker"]).any()
    x["et"] = x.decision_ts.dt.tz_convert(ET)
    x["slot"] = x.endpoint.dt.hour
    x["start_lag_min"] = (x.inference_start-x.endpoint).dt.total_seconds()/60
    x["compute_sec"] = (x.inference_end-x.inference_start).dt.total_seconds()
    x["decision_lag_min"] = (x.decision_ts-x.endpoint).dt.total_seconds()/60
    runs=x.drop_duplicates(["module","run_id"])
    print(runs.groupby(["module","slot","fresh"]).agg(n=("run_id","size"),liquid_dates=("snapshot","count"),
          start_lag=("start_lag_min","median"),compute_s=("compute_sec","median"),
          decision_lag=("decision_lag_min","median")).round(3).to_string())
    print(pd.crosstab(x.module,x.watch))
    r=x[x.watch=="review"].copy()
    kinds=[{e["kind"] for e in json.loads(row.evidence) if e["key"] in json.loads(row.triggers)}
           for row in r.itertuples()]
    r["news"]=["story" in value for value in kinds]
    r["group"]=["group" in value for value in kinds]
    print(r.groupby("module").agg(reviews=("ticker","size"),names=("ticker","nunique"),
          story=("news","sum"),group=("group","sum")).to_string())
    orders=decision_orders()
    orders=orders[orders.module.isin(MODULES)&orders.decision_id.notna()&orders.side.eq("buy")].copy()
    orders["at"]=pd.to_datetime(orders.recorded_at,format="mixed",utc=True).dt.tz_convert(ET)
    orders=orders[orders["at"].dt.strftime("%F")<=END]
    links=orders.merge(x,left_on=["decision_id","ticker","module"],right_on=["run_id","ticker","module"],
                       how="left",validate="m:1",indicator=True)
    print("buy records with IDs",len(orders),"matched scheduled candidates",links.run_id.notna().sum())
    links=links[links.run_id.notna()].copy()
    rejected=links[links.status.eq("rejected")]
    print("buying power",rejected.reject_message.str.contains("buying power",case=False,na=False).sum(),
          "of",len(rejected),"rejections on",rejected.ticker.nunique(),"names")
    print("record period",links["at"].min(),links["at"].max())
    summary=links.assign(filled=links.first_fill_at.notna()).groupby(["module","decision_id","ticker"]).agg(
        filled=("filled","max"),rejected=("status",lambda v:v.eq("rejected").any()))
    print("unique module,decision,ticker groups",len(summary),"with fills",summary.filled.sum(),
          "rejected and no fill",int((summary.rejected&~summary.filled).sum()))
    links["fill"]=pd.to_datetime(links.first_fill_at,format="mixed",utc=True).dt.tz_convert(ET)
    links["deferred"]=(links["at"].dt.date>links.et.dt.date)
    links["decision_to_record_s"]=(links["at"]-links.et).dt.total_seconds()
    links["decision_to_fill_s"]=(links["fill"]-links.et).dt.total_seconds()
    print(links.groupby(["module","route","deferred","status"]).agg(records=("ticker","size"),
          record_s=("decision_to_record_s","median"),fill_s=("decision_to_fill_s","median")).round(2).to_string())
    case=x[x.ticker.isin(CASES)].sort_values("et")
    print("Case coverage, scheduled decisions only")
    print(pd.crosstab(case.ticker,case.watch))
    cols=["et","ticker","module","rank","liquid_rank","watch","action","gate_reason"]
    print(case[(case.et.dt.strftime("%F %H")=="2026-11-25 14")|case.watch.eq("selected")][cols].to_string(index=False))
    print("First review per module and symbol")
    print(case[case.watch.eq("review")].drop_duplicates(["module","ticker"])[cols].to_string(index=False))
    audit=Path("Data/inference/momentum_expansion/live_signal_audit.jsonl")
    with audit.open() as f:
        for line in f:
            row=json.loads(line)
            for symbol,reason in (row.get("dispositions") or {}).items():
                if str(row.get("bar",""))[:10]==END and symbol.startswith("MU2"):
                    print(END,symbol,reason)


if __name__=="__main__":
    run()
