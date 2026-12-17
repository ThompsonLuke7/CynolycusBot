"""Independent evidence at archived scheduled decisions. This reads no subsequent returns."""
import pandas as pd
from paper import decisions, et, END
from pathlib import Path

GROUP = Path("Data/research/group_state_shadow")


def clean(news):
    x=news.copy()
    x["published"]=et(x.timestamp)
    x["ready"]=et(x.scored_at)
    x=x[x.ready.ge(x.published)&x.ready.dt.strftime("%F").le(END)&
        x.information_direction.eq("forward_looking")&x.headline.notna()].copy()
    x=x[~x.headline.str.contains(r"stock price, news, quote|stock quote|quote & news",case=False,regex=True)]
    x["story"]=x.headline.str.lower().str.replace(r"[^a-z0-9]+"," ",regex=True).str.strip()
    # Freeze the earliest observed copy. A later re-poll cannot renew its freshness.
    return x[x.story.ne("")].sort_values(["ready","record_id"]).drop_duplicates(["ticker","story"])


def fresh(news,t):
    return news[(news.ready<=t)&(news.published>=t-pd.Timedelta(hours=24))]


def states():
    gs=pd.read_parquet(GROUP/"group_state_log.parquet")
    st=pd.read_parquet(GROUP/"stock_state_log.parquet")
    gs["ready"]=et(gs.logged_at_utc)
    st["ready"]=et(st.logged_at_utc)
    gs=gs[~gs.stale_cache&~gs.logged_late&gs.session.le(END)].sort_values("ready").copy()
    assert not gs.duplicated(["group","session"]).any() and not st.duplicated(["ticker","session"]).any()
    return gs,st


def group_updates(gs,st,t):
    x=gs[(gs.ready<=t)&gs.group.eq("ai_core")].sort_values("session")
    if len(x)<2 or t-x.ready.iloc[-1]>pd.Timedelta(days=4):
        return set(),False
    last=x.iloc[-1]
    people=st[(st.session==last.session)&(st.ready<=t)]
    names=set(people[people.ai_groups.fillna("").str.split(",").apply(lambda tags:"ai_core" in tags)].ticker)
    return names,last.breadth20>x.iloc[-2].breadth20


if __name__=="__main__":
    raw=pd.read_parquet("signals/news/data/processed/live_catalyst_records.parquet")
    n=clean(raw)
    gs,st=states()
    rows=[]
    for run,p in decisions():
        if run["kind"]!="scheduled":
            continue
        t=run["when"]
        tickers=set(fresh(n,t).ticker)
        group,up=group_updates(gs,st,t)
        a=p.loc[p.score.notna(),["ticker","score","selected"]].copy()
        a["pct"]=a.score.rank(pct=True)
        a["review"]=a.pct.ge(.9)&~a.selected
        a["news"]=a.ticker.isin(tickers)
        a["ai"]=a.ticker.isin(group)
        a["improving"]=a.ai&up
        a["both"]=a.improving&a.news
        a["module"]=run["module"]
        a["when"]=t
        rows.append(a)
    x=pd.concat(rows,ignore_index=True).sort_values("when")
    print("publication and observation verified stories since Nov 17",len(n[n.ready.dt.strftime("%F").ge("2026-11-17")]))
    print("usable AI timestamps",gs[gs.group.eq("ai_core")].session.nunique())
    for key,z in x.groupby("module"):
        b=z[z.review]
        print(key,"decisions",z.when.nunique(),"top decile unselected",len(b),
              "with timely story",b.news.sum(),"AI covered",b.ai.sum(),"improving",b.improving.sum(),
              "both",b.both.sum(),"distinct names",b[b.both].ticker.nunique())
        prev=z.groupby("ticker")[["news","improving","review"]].shift()
        changed=prev.review.eq(True)&z.review&((prev.news.eq(False)&z.news)|(prev.improving.eq(False)&z.improving))
        print("new evidence on retained watch",changed.sum(),"unique",z[changed].ticker.nunique())
    print("last five observations")
    print(gs[gs.group=="ai_core"].tail(5)[["session","logged_at_utc","state","breadth20"]].to_string(index=False))
