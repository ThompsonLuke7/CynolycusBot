"""Scheduled FOMC statements 2010-2026: date, release time (ET), press conference, statement text, dissents.

Sources (fetched once, cached raw under Data/research/fomc/raw/fed_html/, never overwritten):
- federalreserve.gov historical pages fomchistorical{YEAR}.htm (2010-2020) and fomccalendars.htm (2021+).
  Only panels headed "... Meeting" count; "Conference Call" and "(unscheduled)" panels are dropped.
- Each statement page /newsevents/press(releases)/monetary{YYYYMMDD}a.htm.

Release time:
- Parsed from "For release at H:MM p.m." where the page has it (about 2013+).
- Pages before ~2019 say "For immediate release". Rule for 2013+: 14:00 ET (the Fed's schedule from January 2013).
  Rule for 2010-2012: 12:30 ET when the meeting had a press conference (2011-2012),
  otherwise 14:15 ET. The Fed moved the statement to 12:30 on press-conference days in 2011-2012. This is checked
  in 03 against the minute of the largest ES move (a timing check, not an outcome).
- Press conference: the meeting panel links fomcpresconf{date}.htm (2011+). On the 2021+ calendar page, every
  meeting has one.

Output: Data/research/fomc/events.parquet with columns
    date, release_et (HH:MM), has_presser, presser_et, text (policy paragraphs), vote_text, dissents, url
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd
import requests

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "Data" / "research" / "fomc" / "raw" / "fed_html"
OUT = REPO / "Data" / "research" / "fomc" / "events.parquet"
BASE = "https://www.federalreserve.gov"
HEADERS = {"User-Agent": "Mozilla/5.0 (research script)"}


def cached(url: str) -> str:
    name = re.sub(r"[^A-Za-z0-9]+", "_", url.removeprefix(BASE)).strip("_") + ".html"
    path = RAW / name
    if not path.exists():
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text)
        time.sleep(0.5)
    return path.read_text()


def meetings_historical(year: int) -> list[dict]:
    html = cached(f"{BASE}/monetarypolicy/fomchistorical{year}.htm")
    rows = []
    for block in re.split(r'<div class="panel panel-default', html)[1:]:
        h5 = re.search(r"<h5[^>]*>(.*?)</h5>", block, re.S)
        head = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h5.group(1))).strip() if h5 else ""
        if "Meeting" not in head or "unscheduled" in head.lower():
            continue
        st = re.search(r'href="(/newsevents/press(?:releases/monetary|/monetary/)(\d{8})a\.htm)"', block)
        if not st:
            continue
        rows.append({"date": st.group(2), "url": BASE + st.group(1), "panel": head,
                     "has_presser": bool(re.search(r"fomcpresconf\d{8}\.htm", block))})
    return rows


def meetings_current() -> list[dict]:
    html = cached(f"{BASE}/monetarypolicy/fomccalendars.htm")
    from signals.market_regime.intraday_state import fomc_statement_days
    scheduled = {d.strftime("%Y%m%d") for d in fomc_statement_days()}
    # The calendar page also links non-meeting releases (e.g. 2025-08-22 longer-run strategy statement):
    # keep only the project's verified scheduled list.
    dates = sorted(set(re.findall(r"/newsevents/pressreleases/monetary(\d{8})a\.htm", html)) & scheduled)
    return [{"date": d, "url": f"{BASE}/newsevents/pressreleases/monetary{d}a.htm", "panel": "calendar",
             "has_presser": True} for d in dates if d >= "20210101"]


def parse_statement(html: str) -> tuple[str | None, str, str]:
    m = re.search(r'<div[^>]*id="article"[^>]*>(.*?)<div[^>]*id="lastUpdate"', html, re.S)
    if not m:
        raise ValueError("no article block")
    body = m.group(1)
    rel = re.search(r"For release at (\d{1,2}):(\d{2}) ([ap])\.m\.", re.sub(r"<[^>]+>", " ", body))
    release = None
    if rel:
        h = int(rel.group(1)) % 12 + (12 if rel.group(3) == "p" else 0)
        release = f"{h:02d}:{rel.group(2)}"
    flat = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)).replace("&#160;", " ").strip()
    flat = flat.split(" Share ", 1)[1] if " Share " in flat else flat
    for stop in (" For media inquiries", " Implementation Note", " Implementation note"):
        flat = flat.split(stop, 1)[0]
    m_vote = re.search(r" Voting (?:for|in favor)", flat)
    policy, vote = (flat[:m_vote.start()], flat[m_vote.start():]) if m_vote else (flat, "")
    return release, policy.strip(), vote.strip()


def main() -> None:
    rows = [r for y in range(2010, 2021) for r in meetings_historical(y)] + meetings_current()
    out = []
    for r in rows:
        release, text, vote = parse_statement(cached(r["url"]))
        d = pd.Timestamp(r["date"])
        if release is None:
            if d.year >= 2013:  # statements moved to 14:00 ET from the January 2013 meeting
                release = "14:00"
            else:
                release = "12:30" if (r["has_presser"] and d.year >= 2011) else "14:15"
        presser = None
        if r["has_presser"]:
            presser = "14:15" if release == "12:30" else "14:30"
        dissents = len(re.findall(r"Voting against", vote)) and len(re.split(r";| and ", vote.split("Voting against", 1)[1].split(", who")[0])) if "Voting against" in vote else 0
        out.append({"date": d, "release_et": release, "has_presser": r["has_presser"], "presser_et": presser,
                    "text": text, "vote_text": vote, "dissents": dissents, "url": r["url"]})
    ev = pd.DataFrame(out).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if (ev["text"].str.len() < 400).any():
        raise ValueError(f"short statement text: {ev.loc[ev['text'].str.len() < 400, 'date'].tolist()}")

    from signals.market_regime.intraday_state import fomc_statement_days
    ref = {d for d in fomc_statement_days() if pd.Timestamp("2016-01-01") <= d <= pd.Timestamp("2026-12-07")}
    mine = {d for d in ev["date"] if d >= pd.Timestamp("2016-01-01")}
    print("2016+ vs fomc_statement_days: only here", sorted(mine - ref), "| only there", sorted(ref - mine))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(OUT, index=False)
    print(f"{len(ev)} scheduled statements {ev.date.min().date()}..{ev.date.max().date()}")
    print(ev.groupby(ev.date.dt.year).agg(n=("date", "size"), presser=("has_presser", "sum"),
                                         t1215=("release_et", lambda s: (s == "14:15").sum()),
                                         t1230=("release_et", lambda s: (s == "12:30").sum()),
                                         t1400=("release_et", lambda s: (s == "14:00").sum())).T.to_string())


if __name__ == "__main__":
    main()
