"""Read-only evidence for swing watch research. Never grants entry permission."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd

from signals.news.subject import issuer_rows
from core.calendar import prev_trading_day


def _utc(values):
    if not isinstance(values.dtype, pd.DatetimeTZDtype):
        if not values.dropna().astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
            raise ValueError("evidence timestamps require a timezone")
    return pd.to_datetime(values, utc=True, format="mixed")


def stories(raw):
    """One record per normalized ticker/headline, frozen at first scoring."""
    x = raw.loc[raw.information_direction.eq("forward_looking") & raw.headline.notna()].copy()
    x = issuer_rows(x)
    x["published"] = _utc(x.timestamp)
    x["ready"] = _utc(x.scored_at)
    x["story"] = x.headline.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    usable = x.ready.ge(x.published) & x.story.ne("") & x.record_id.notna()
    usable &= ~x.headline.str.contains(r"stock price, news, quote|stock quote|quote & news", case=False)
    return x[usable].sort_values(["ready", "record_id"]).drop_duplicates(["ticker", "story"])


def observed_groups(groups, stocks):
    if groups.duplicated(["group", "session"]).any() or stocks.duplicated(["ticker", "session"]).any():
        raise ValueError("ambiguous historical group membership")
    g = groups.assign(session=pd.to_datetime(groups.session).dt.strftime("%F"), ready=_utc(groups.logged_at_utc))
    s = stocks.assign(session=pd.to_datetime(stocks.session).dt.strftime("%F"), ready=_utc(stocks.logged_at_utc))
    return g[g.stale_cache.eq(False) & g.logged_late.eq(False)], s


def evidence_at(news, groups, stocks, when):
    """Use only observations visible by this decision. Missing coverage stays unknown."""
    if when.tzinfo is None:
        raise ValueError("timezone required")
    events = defaultdict(list)
    if news is not None:
        fresh = news[(news.ready <= when) & (news.published >= when - pd.Timedelta(hours=24))]
        for row in fresh.itertuples():
            events[row.ticker].append(dict(kind="story", key=str(row.record_id),
                published=row.published.isoformat(), ready=row.ready.isoformat(),
                source=str(row.source), family=str(row.catalyst_family)))
    if groups is None or stocks is None:
        return events
    available = groups[(groups.ready <= when) & (groups.ready >= when - pd.Timedelta(days=4))]
    if available.empty:
        return events
    session = available.session.max()
    if session > when.tz_convert("America/New_York").date().isoformat():
        raise ValueError("future group session")
    previous = prev_trading_day(date.fromisoformat(session)).isoformat()
    before = groups[(groups.session == previous) & (groups.ready <= when)].set_index("group")
    changes = {}
    for row in available[available.session == session].itertuples():
        if row.group not in before.index:
            continue
        old = before.loc[row.group]
        delta = row.breadth20 - old.breadth20
        if np.isfinite(delta) and old.state_rule == row.state_rule and old.basket_version == row.basket_version:
            changes[row.group] = (row, float(delta), max(row.ready, old.ready))
    members = stocks[(stocks.session == session) & (stocks.ready <= when)]
    for row in members.itertuples():
        tags = set(str(row.ai_groups).split(","))
        if pd.notna(row.sector_confident) and row.sector_confident and pd.notna(row.sector):
            tags.add("sector:" + row.sector)
        for tag in sorted(tags.intersection(changes)):
            group, delta, ready = changes[tag]
            events[row.ticker].append(dict(kind="group", key=tag + "/" + session,
                ready=max(ready, row.ready).isoformat(), breadth_change=delta, state=group.state))
    return events
