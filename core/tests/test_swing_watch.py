from types import SimpleNamespace

import pandas as pd
import pytest

from scripts.decision_state.swing_watch import transition
from signals.group_state.watch_evidence import stories, observed_groups, evidence_at


def test_availability_and_repoll():
    t = pd.Timestamp("2026-11-25 15:00", tz="America/New_York")
    records = pd.DataFrame(dict(ticker=["MU"]*2, headline=["MU wins!", "MU WINS"], record_id=["a", "b"],
                                source=["a", "b"], catalyst_family=["x"]*2,
                                timestamp=[t, t+pd.Timedelta(days=2)], scored_at=[t+pd.Timedelta(minutes=1),
                                t+pd.Timedelta(days=2)], information_direction=["forward_looking"]*2))
    n = stories(records)
    assert not evidence_at(n,None,None,t)
    assert len(evidence_at(n,None,None,t+pd.Timedelta(hours=1))["MU"]) == 1
    assert not evidence_at(n,None,None,t+pd.Timedelta(days=2))
    with pytest.raises(ValueError):
        stories(records.assign(scored_at=t.tz_localize(None)))


def test_group_change_needs_two_timely_reports_and_known_membership():
    t = pd.Timestamp("2026-12-02T00:00Z")
    g = pd.DataFrame(dict(session=["2026-11-30","2026-12-01"], group=["ai_core"]*2, state_rule=["v"]*2,
                          basket_version=["v"]*2, stale_cache=[False]*2, logged_late=[False]*2,
                          breadth20=[.2,.6],state=["low","normal"],logged_at_utc=[t-pd.Timedelta(days=1),t]))
    s = pd.DataFrame([dict(session="2026-12-01",ticker="MU",sector_confident=False,
                           ai_groups="ai_core",logged_at_utc=t+pd.Timedelta(minutes=1))])
    assert not evidence_at(None,*observed_groups(g,s),t)
    when = t+pd.Timedelta(hours=1)
    event = evidence_at(None,*observed_groups(g,s),when)["MU"][0]
    assert event["breadth_change"] == pytest.approx(.4)
    assert not evidence_at(None,*observed_groups(g.assign(logged_late=[True,False]),s),when)


def test_watch_expiry_new_evidence_and_reset():
    t = pd.Timestamp("2026-11-25 14:30",tz="America/New_York")
    row = SimpleNamespace(pct=.95,model_hash="m",selected=False)
    state, action, _ = transition(None,row,[],t)
    assert action=="added" and str(state["through"])=="2026-12-01"
    row.pct=.8
    facts=[dict(key="a",ready=t+pd.Timedelta(minutes=2),kind="story")]
    current,action,ids=transition(state,row,facts,t+pd.Timedelta(hours=1))
    assert action=="review" and ids==["a"]
    assert transition(current,row,facts,t+pd.Timedelta(hours=2))[1]=="retained"
    assert transition(current,row,[],t+pd.Timedelta(days=7))[0] is None
    row.model_hash="m2"
    assert transition(state,row,facts,t+pd.Timedelta(hours=1))[0] is None
    row.selected=True
    assert transition(state,row,facts,t+pd.Timedelta(hours=1))[1]=="selected"
