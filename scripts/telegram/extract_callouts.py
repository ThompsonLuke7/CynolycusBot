"""Rule-based extraction of option callouts from a Telegram channel snapshot (no LLM).

Schema `telegram_callouts_rules_v1`. Built for the PrimeOption free channel, which
forwards the VIP channel's posts. Three record kinds come out:

* entry  - a stated option entry with a price: bot format "Opened 10 SPXW 7740C 09/23
           @ $5.15", "BTO 25 spx 7260c 11/23 @ 4.00", "SPY 771 CALL @.44 0DTE",
           "$ULS / 16 OCT 26 $70 CALL / $1.05", "$BE 9/25 300c @3.20".
* close  - a stated exit with a price: bot format "Closed|Partially Closed ... @ $x
           (Entry: $y) | Gain: z%", plus "TSLA 345C 08/19 $1.33 (entry: $0.65) | Gain: 104%".
* claim  - a result brag with a % and/or price but no stated exit fill: "✅ SPY 778c +23%",
           "$1.40 on DOX here! 16% return", "SPY UP 58% AT 1.22", "$0.60 ➡️ $2.40 300% GAINER".

Timing: every record carries `alert_utc`, the ORIGINAL post time. Forwarded posts use the
forward header's date (when the VIP posted it), not the free-channel repost time; the
repost time is kept as `seen_utc` because free-channel members only saw it then.

Text normalisation (documented because it changes what is parsed):
* newlines and "|" become " / ";
* OCR artefact: a capital O between strike digits and C/P is read as 0 ("SPXW 780OC" ->
  "7800C", "COIN 16OC" -> "160C"). The posts are evidently OCR'd from screenshots
  ("otal Protit: 5+8790"). Whether the corrected contract exists is checked later
  against market data, not assumed;
* thousands separators in strikes are removed ("$26,600 PUT").

Exclusions: third-party flow alerts ("Discovery Alert", "premium", "sweep"), posts with
no contract, entries with no price, and questions/watchlist wording ("watchlist",
"looking", "waiting"). Expiry: MM/DD (year inferred from the post date, rolled forward
when the date has passed by >7 days), "DD MON YY", "0DTE"/"ODTE" (= post day, ET), "nDTE"
(kept as dte_hint and resolved against listed contracts later). No expiry stated ->
`expiry=None`, resolved later to the nearest listed expiry and flagged.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
SCHEMA = "telegram_callouts_rules_v1"
MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
NOT_TICKERS = {"BTO", "STC", "THE", "AND", "FOR", "UP", "IN", "AT", "OF", "ITM", "OTM", "ATM",
               "DTE", "ODTE", "EXP", "LOTTO", "CALL", "CALLS", "PUT", "PUTS", "VIP", "FREE", "ME",
               "IM", "I", "MY", "A", "TO", "NOW", "HERE", "BACK", "OPENED", "CLOSED", "AVG", "ENTRY",
               "GAIN", "RISKY", "PLAY", "JUST", "TOOK", "TAKE", "HALF", "SIZE", "SWING", "STRONG",
               "SETUP", "HIGH", "WEEK", "TODAY", "GOOD", "NEW", "ALL", "OUT", "SOLD", "SELL", "BUY",
               "BOUGHT", "ADD", "ADDED", "TRIM", "TP", "SL", "STOP", "NEXT", "AM", "ET", "WE", "THIS", "THAT",
               "WAS", "WERE", "SOME", "MORE", "AGAIN", "LIGHT", "HEAVY", "STARTER", "CONTRACT", "CONTRACTS", "SHORT",
               "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "SEPT", "OCT", "NOV", "DEC"}
# Real tickers that are also English words: accepted only when written in capitals.
AMBIGUOUS = {"ON", "NOW", "ALL", "IT", "PM", "SO", "ARE", "AN"}
EXCLUDE = re.compile(r"(?i)discovery alert|\$[\d,]{5,}\s+premium|\bsweep|unusual (options )?activity|"
                     r"contracts @|watch ?list|looking (@|at) |waiting|\bif\b.*\bbreaks?\b")

_STRIKE = r"\$?(?P<strike>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_RIGHT = r"(?P<right>calls?|puts?|[cp])\b"
_ROOT = r"\$?(?P<root>[A-Za-z]{1,5})"
_MMDD = r"(?P<mmdd>\d{1,2}/\d{1,2})(?:/\d{2,4})?"
_DMY = r"(?<![\d.])(?P<dmy>\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\s+(?:20)?\d{2})(?!\d)"
# "OCT 16", "NOV 27, 2026"
_MDY = r"(?P<mdy>(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\.?\s+\d{1,2}(?:,?\s+20\d{2})?)(?![\d/])"
_PRICE = r"(?P<price>\d*\.\d+|\d+)"

# root strike right [expiry]      e.g. "SPXW 7740C 09/23", "SPY 771 CALL 0DTE", "TSLA 380P 3DTE"
P_RSR = re.compile(_ROOT + r"\s*(?:/\s*)?(?<=[\s/])" + _STRIKE + r"\s*" + _RIGHT +
                   r"(?:\s*(?:exp\.?\s*)?(?:" + _MMDD + r"|(?P<dte>\d+|o)dte))?", re.I)
# root mm/dd strike right         e.g. "$BE 9/25 300c", "HIMS 10/16 31C"
P_RDSR = re.compile(_ROOT + r"\s+" + _MMDD + r"\s+" + _STRIKE + r"\s*" + _RIGHT, re.I)
# mm/dd root strike right         e.g. "11/13 SBUX 115c", "11/11 NVDA 185c"
P_DRSR = re.compile(_MMDD + r"\s+" + _ROOT + r"\s+" + _STRIKE + r"\s*" + _RIGHT, re.I)
# root / DD MON YY $strike CALL   e.g. "$ULS / 16 OCT 26 $70 CALL / $1.05", "$PBH / $50 16 OCT 26 CALL"
_PIPE_HEAD = _ROOT + r"[^A-Za-z0-9$]*(?:/\s*)?"
# "$AME / $250 CALL | 18 SEP 26 / $0.70": strike-first block; root = the post's leading ticker
P_STRIKE_FIRST = re.compile(r"(?:^|/)\s*\$(?P<strike>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s+"
                            r"(?P<right>calls?|puts?)\b", re.I)
P_LEAD_ROOT = re.compile(r"^[^A-Za-z$]*\$?(?P<root>[A-Z]{1,5})\b")
P_PIPES = (re.compile(_PIPE_HEAD + _DMY + r"\s+" + _STRIKE + r"\s+" + _RIGHT, re.I),
           re.compile(_PIPE_HEAD + _STRIKE + r"\s+" + _DMY + r"\s+" + _RIGHT, re.I),
           re.compile(_PIPE_HEAD + r"(?P<zdte>0DTE)\s+" + _STRIKE + r"\s+" + _RIGHT, re.I))

PCT = re.compile(r"(?<![\d.])(?P<sign>[+-])?\s?(?P<pct>\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s?%")
ARROW = re.compile(r"\$?(?P<a>\d*\.\d+|\d+)\s*(?:➡️|➡|->|→|\bto\b)\s*\$?(?P<b>\d*\.\d+|\d+)", re.I)


def normalise(text: str) -> str:
    t = text.replace("\r", "").replace("\u200b", "").replace("\u00b7", " / ")
    t = t.replace("|", " / ").replace("\n", " / ")
    t = re.sub(r"(\d)O([CPcp])\b", r"\g<1>0\2", t)
    t = re.sub(r"\b(\d+)O(C|P|c|p)\b", r"\g<1>0\2", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def _et_day(utc_iso: str) -> date:
    return pd.Timestamp(utc_iso).tz_convert(ET).date()


def parse_mmdd(mmdd: str, posted: date) -> date | None:
    m, d = (int(x) for x in mmdd.split("/")[:2])
    try:
        exp = date(posted.year, m, d)
    except ValueError:
        return None
    if exp < posted - timedelta(days=7):
        exp = date(posted.year + 1, m, d)
    return exp


def parse_dmy(dmy: str) -> date | None:
    d, mon, yy = dmy.upper().split()
    try:
        return date(int(yy) if len(yy) == 4 else 2000 + int(yy), MONTHS[mon[:3]], int(d))
    except (KeyError, ValueError):
        return None


def parse_mdy(mdy: str, posted: date) -> date | None:
    parts = re.findall(r"[A-Z]+|\d+", mdy.upper())
    try:
        mon, d = MONTHS[parts[0][:3]], int(parts[1])
        if len(parts) > 2:
            return date(int(parts[2]), mon, d)
        return parse_mmdd(f"{mon}/{d}", posted)
    except (KeyError, ValueError, IndexError):
        return None


def _expiry_near(t: str, posted: date) -> date | None:
    """Expiry written anywhere in the post: 0DTE, DD MON YY, MON DD[, YYYY], or MM/DD."""
    if re.search(r"(?i)\b[0o]dte\b", t):
        return posted
    for rx, fn in ((_DMY, lambda m: parse_dmy(m.group("dmy"))), (_MDY, lambda m: parse_mdy(m.group("mdy"), posted)),
                   (_MMDD, lambda m: parse_mmdd(m.group("mmdd"), posted))):
        m = re.search(rx, t, re.I)
        if m:
            return fn(m)
    return None


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def find_contract(t: str, posted: date) -> dict | None:
    """First option contract mentioned in normalised text, with its span end."""
    best = None
    for pat in (*P_PIPES, P_RDSR, P_DRSR, P_RSR):
        for m in pat.finditer(t):
            g = m.groupdict()
            root = g["root"].upper()
            if root in NOT_TICKERS or (root in AMBIGUOUS and g["root"] != root):
                continue
            strike = _num(g["strike"])
            if strike <= 0:
                continue
            right = "C" if g["right"][0].lower() == "c" else "P"
            expiry, dte_hint = None, None
            if g.get("mmdd"):
                expiry = parse_mmdd(g["mmdd"], posted)
            elif g.get("dmy"):
                expiry = parse_dmy(g["dmy"])
            elif g.get("zdte"):
                expiry = posted
            elif g.get("dte"):
                if g["dte"].lower() in ("0", "o"):
                    expiry = posted
                else:
                    dte_hint = int(g["dte"])
            if expiry is None and dte_hint is None:  # expiry stated elsewhere in the post?
                expiry = _expiry_near(t, posted)
            cand = {"root": root, "strike": strike, "right": right,
                    "expiry": expiry.isoformat() if expiry else None, "dte_hint": dte_hint,
                    "span": (m.start(), m.end())}
            if best is None or m.start() < best["span"][0]:
                best = cand
        if best is not None and pat in P_PIPES:
            break
    if best is None:
        m, lead = P_STRIKE_FIRST.search(t), P_LEAD_ROOT.match(t)
        if m and lead and lead.group("root") not in NOT_TICKERS:
            exp = _expiry_near(t[m.end():], posted) or _expiry_near(t, posted)
            best = {"root": lead.group("root"), "strike": _num(m.group("strike")),
                    "right": "C" if m.group("right")[0].lower() == "c" else "P",
                    "expiry": exp.isoformat() if exp else None, "dte_hint": None, "span": (m.start(), m.end())}
    return best


def _price_after(t: str, pos: int) -> float | None:
    """Entry price: '@ x' anywhere after the contract, else the first '$x' / bare decimal
    after it (pipe format and 'AMZN 250C 11/2 1.70')."""
    rest = t[pos:]
    m = re.search(r"(?:@|\bat\b|\bentry\s*:?)\s*(?:\.\s+)?\$?\s*" + _PRICE + r"(?![\d/%])", rest, re.I)
    if m:
        return float(m.group("price"))
    # strip dates / DTE / 'exp' so the first remaining decimal (or $int) is the premium
    r2 = re.sub(_DMY, " ", rest[:80], flags=re.I)
    r2 = re.sub(_MDY, " ", r2, flags=re.I)
    r2 = re.sub(r"(?i)\d{1,2}/\d{1,2}(?:/\d{2,4})?|\b\d*[o0]?dte\b|\bexp\.?|\(w\)", " ", r2)
    m = re.search(r"(?<![\d$])(?P<price>\d*\.\d+)(?![\d%])|\$(?P<dprice>\d+(?:\.\d+)?)(?![\d%])", r2[:45])
    if m:
        return float(m.group("price") or m.group("dprice"))
    return None


def _first(rx: str, t: str, flags=re.I) -> str | None:
    m = re.search(rx, t, flags)
    return m.group(1) if m else None


def parse_bot(t: str, posted: date) -> dict | None:
    """'Opened|Closed|Partially Closed {qty} {root} {strike}{C|P} {mm/dd} @ $x ...'."""
    m = re.match(r"(?i)\s*(?P<kind>partially\s+closed|closed|opened)\s+(?:(?P<qty>\d+)\s+)?" + _ROOT +
                 r"\s+" + _STRIKE + r"\s*(?P<right>[cp])\b\s*(?:" + _MMDD + r")?", t)
    if not m:
        return None
    g = m.groupdict()
    kind = g["kind"].lower()
    rec = {"kind": "entry" if kind == "opened" else "close", "partial": kind.startswith("partially"),
           "root": g["root"].upper(), "strike": _num(g["strike"]), "right": g["right"].upper(),
           "expiry": parse_mmdd(g["mmdd"], posted).isoformat() if g.get("mmdd") else None,
           "dte_hint": None, "qty": int(g["qty"]) if g.get("qty") else None}
    rest = t[m.end():]
    rest_no_entry = re.split(r"(?i)\(?\s*entry", rest)[0]
    rec["price"] = (float(x) if (x := _first(r"@\s*/?\s*\$?\s*/?\s*(\d*\.\d+|\d+)", rest_no_entry)) else
                    float(x) if (x := _first(r"\$\s*(\d*\.\d+|\d+)", rest_no_entry)) else None)
    if rec["kind"] == "close":
        e = _first(r"entry\s*:?\s*/?\s*\$?\s*/?\s*(\d*\.\d+|\d+)", rest)
        rec["claimed_entry"] = float(e) if e else None
        gain = _first(r"gain\s*:?\s*([+-]?\s?\d+(?:\.\d+)?)\s?%", rest)
        rec["claimed_gain_pct"] = float(gain.replace(" ", "")) if gain else None
        rec["claimed_open_time_et"] = _first(r"opened\s*:\s*(\d{1,2}:\d{2}\s*[ap]m)", rest)
        tc = re.search(r"(?i)total closed\s*:\s*(\d+)\s*/\s*(\d+)", rest)
        rec["total_closed"] = f"{tc.group(1)}/{tc.group(2)}" if tc else None
        tp = _first(r"total pro[fl]it\s*:\s*\$?\s*([+-]?\$?[\d,]+(?:\.\d+)?)", rest)
        rec["claimed_total_profit"] = _num(tp.replace("$", "")) if tp else None
        if rec["price"] is None and rec["claimed_entry"] and rec["claimed_gain_pct"] is not None:
            # "Partially Closed 15 TSLA 400C 11/20 / (Entry: $2.20) | Gain: +45.5%": no fill printed
            rec["price"] = round(rec["claimed_entry"] * (1 + rec["claimed_gain_pct"] / 100), 2)
            rec["price_derived"] = True
    return rec


TARGET_TALK = re.compile(r"(?i)\b(?:can|could|will|might|should)\s+(?:go|run|double|triple|hit|pay)\b[^/]*|"
                         r"\bsafe\s*\+?\d+%[^/]*|\btarget\b[^/]*|\bpotential\b[^/]*|\bpt\b[^/]*")


def classify(t: str) -> str:
    t = TARGET_TALK.sub(" ", t)
    low = t.lower()
    if re.search(r"\(\s*entry", low) or re.search(r"\bgain\s*:?\s*[+-]?\s?\d", low):
        return "close"
    if re.match(r"\W*(sold|stc|sell|selling|closed? out|all out|i'?m out|im out|cut)\b", low):
        return "close"
    if re.match(r"\s*(bto|opened)\b", low) or re.search(r"\b(i'?m in|im in|in @|took a|entry)\b", low):
        return "entry"
    if re.search(r"\b(stc|sold|out)\b", low) and PCT.search(t):
        return "close"
    if PCT.search(t) or ARROW.search(t) or re.search(r"\bbags?\b|\bbanger\b|\bran\b", low):
        return "claim"
    return "entry"


def extract_message(row: dict) -> list[dict]:
    raw = (row.get("text") or "").strip()
    if not raw:
        return []
    fwd = row.get("fwd_from") or {}
    alert_utc = fwd.get("date_utc") or row["date_utc"]
    posted = _et_day(alert_utc)
    t = normalise(raw)
    base = {"msg_id": row["id"], "vip_msg_id": fwd.get("channel_post"), "forwarded": bool(fwd),
            "alert_utc": alert_utc, "seen_utc": row["date_utc"], "edited": bool(row.get("edit_date_utc")),
            "text": raw[:400]}
    bot = parse_bot(t, posted)
    if bot:
        return [{**base, "fmt": "bot", **bot}]
    if EXCLUDE.search(t) or t.endswith("?"):
        return []
    if len(list(P_RSR.finditer(t))) >= 3:  # multi-contract recap ("I gave you all: ...")
        return []
    c = find_contract(t, posted)
    kind = classify(t)
    if c is None:
        if kind == "claim":  # "$1.40 on DOX here! 16% return" / "RLI UP +100%": ticker only
            m = (re.search(r"(?i)\bon\s+\$?([A-Z]{1,5})\b", t) if re.search(r"(?i)\bon\s+\$?[A-Z]{1,5}\s+here", t)
                 else re.search(r"^\W*\$?([A-Z]{1,5})\s+up\b", t, re.I))
            if m and m.group(1).upper() not in NOT_TICKERS:
                return [{**base, "fmt": "claim_ticker", "kind": "claim", "root": m.group(1).upper(),
                         "strike": None, "right": None, "expiry": None, "dte_hint": None,
                         **claim_fields(t)}]
        return []
    rec = {**base, "root": c["root"], "strike": c["strike"], "right": c["right"],
           "expiry": c["expiry"], "dte_hint": c["dte_hint"]}
    if kind == "entry":
        price = _price_after(t, c["span"][1])
        if price is None:
            return []
        qty = _first(r"(?i)\b(?:bto|bought|opened)\s+(\d+)\b", t)
        return [{**rec, "fmt": "alert", "kind": "entry", "price": price, "qty": int(qty) if qty else None}]
    if kind == "close":
        head = re.split(r"(?i)\(\s*(?:entry|actual cost)", t)[0]
        price = _price_after(head, c["span"][1])
        ce = _first(r"\(\s*(?:entry|actual cost)\s*:?\s*/?\s*\$?\s*(\d*\.\d+|\d+)", t)
        return [{**rec, "fmt": "alert", "kind": "close", "price": price,
                 "claimed_entry": float(ce) if ce else None, **claim_fields(t)}]
    return [{**rec, "fmt": "alert", "kind": "claim", **claim_fields(t)}]


def claim_fields(t: str) -> dict:
    t = TARGET_TALK.sub(" ", t)
    pcts = [m for m in PCT.finditer(t)]
    pct = None
    if pcts:
        m = max(pcts, key=lambda m: _num(m.group("pct")))
        neg = m.group("sign") == "-" or re.search(r"(?i)\bloss\b|❌|❎|\bcut\b|\bdown\s+\d", t)
        pct = _num(m.group("pct")) * (-1 if neg else 1)
    arrow = ARROW.search(t)
    at = _first(r"(?i)\b(?:at|@)\s*\$?(\d*\.\d+)", t) or _first(r"^\W*\$(\d*\.\d+)\s+on\b", t)
    return {"claimed_gain_pct": pct,
            "claimed_from": float(arrow.group("a")) if arrow else None,
            "claimed_price": float(arrow.group("b")) if arrow else (float(at) if at else None)}


def extract(snapshot: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in snapshot.open(encoding="utf-8")]
    out = [rec for r in rows for rec in extract_message(r)]
    df = pd.DataFrame(out)
    df.insert(0, "schema", SCHEMA)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    df = extract(a.snapshot)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(a.out, orient="records", lines=True, force_ascii=False)
    print(df.groupby(["kind", "fmt"]).size().to_string())
    print(f"{len(df)} records -> {a.out}")


if __name__ == "__main__":
    main()
