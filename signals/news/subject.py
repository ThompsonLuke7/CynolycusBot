"""Positive evidence required before a record can count as news about a ticker.

This is an attribution policy, independent of sentiment, event materiality and
market outcomes. Provider tags, body text, article URLs and model scores cannot
supply missing subject evidence. Structured feeds have separate identity rules.
"""
from __future__ import annotations

import functools
import re
from itertools import repeat
from pathlib import Path
from uuid import uuid4

from signals.news.ticker_relevance import (
    AMBIGUOUS_TICKERS, COMPANY_ALIASES, _LEGAL_SUFFIXES, _MARKET_CONTEXT,
    _TOKEN_STOPWORDS, _norm, company_names,
)

VERSION = "issuer-subject@8"
_STRUCTURED = {"finra_short_spike", "cboe_options_flow", "yf_options_flow", "fmp_transcripts"}
_QUOTE = re.compile(
    r"\b[A-Z.\-]{1,8}\d{6}[CP]\d{8}\b|\b(?:interactive stock chart|historical (?:stock )?prices? (?:&|and) data|"
    r"stock price, news, quote|stock forecasts?\s*$|stock quote (?:&|and) news|stock options chain|stock price and data|stock chart|holding history|quote comparison|bond price and quote|\b[a-z]+ insights ai\s*$|tokenized stock|quotes? (?:&|and) news|"
    r"(?:stock )?price predictions? (?:for )?\d{4}|earnings date and reports|stock forecast and price target|stock comparison|side by side|"
    r"stock price, news (?:&|and) analysis|stock forecast (?:&|and) analyst predictions|"
    r"what are (?:investment firms|analysts) saying about|market cap:|stock price forecast|"
    r"short interest (?:&|and) short float|earnings date:|share price today|live chart|seasonal returns chart|stock forum)|"
    r"^(?:REG|RNS)\s+-\s+", re.I)
_ROUNDUP = re.compile(
    r"\b(?:stock market today|stocks to watch|stocks in focus|market movers|top gainers and losers|"
    r"stocks? moving in|other (?:big )?stocks moving|fund\b.{0,40}\bportfolio performance|final trades?|analyst blog highlights|featured highlights|stocks? making the biggest moves)\b", re.I)
_SECONDARY = re.compile(
    r"\b(?:amid|ahead of|in the wake of|in sympathy with|on the heels of|inspired by|"
    r"thanks to|despite|profiling|including|similar to|compared (?:with|to)|unlike|"
    r"following|while|after|according to|as (?:rival|peer))\b", re.I)
_ANALYST = re.compile(
    r"\b(?:raises?|cuts?|lifts?|lowers?|adjusts?|trims?|hikes?|boosts?|reiterates?|maintains?|"
    r"upgrades?|downgrades?|initiates?|starts?|resumes?|reinstates?|names?|named|picks?|thinks|sees|calls|likes)\b", re.I)
_RATING = re.compile(r"\b(?:rating|price target|coverage|buy|hold|neutral|overweight|underweight|top pick|upside|"
                     r"equal[- ]?weight|market weight|sector weight|peer perform|in-line|reduce|accumulate|sell|"
                     r"outperform|underperform|sector perform|market perform)\b", re.I)
_BROKER = frozenset("BAC BCS BMO BNS C CS DB EVR GS HLI JEF JPM KEY MS NMR PIPR RY SCHW HSBC ING MUFG TD SAN BBVA CM LAZ RJF "
                    "SF STT TD TFC UBS WFC".split())
_GENERIC = frozenset("american national international united general first global group capital digital "
                     "industrial one new royal bank valley enterprise strategy clear silicon southern northern "
                     "blackstone brookfield state super energy equity federal alliance community liberty "
                     "open applied standard eastern western commercial public wells charles".split()) - {"blackstone"}
_COMMON_SYMBOL = AMBIGUOUS_TICKERS | _TOKEN_STOPWORDS | frozenset(
    "ASX DOW GAP FORM WWW CFO APP NEXT FIVE AD AS GOLD LNG SEC CEO COO AI PM AM EV NET WELL "
    "RBC PRG EQT LOW HIGH CAR COST DTE DD NOTE AA REAL DAY EOD ATE ATH BIO ETF ITM OTM GPS "
    # legal-form suffixes of other companies ("Fabasoft AG", "Bkg Property Group Se", "Astro S.A.")
    "AG SE SA AB BV NV OY ASA PLC SPA".split())
_ALIASES = {"AAPL": ("Apple",), "NVDA": ("Nvidia",), "TSLA": ("Tesla",), "MU": ("Micron",),
            "AMD": ("Advanced Micro Devices",), "MSFT": ("Microsoft",), "AMZN": ("Amazon",),
            "GOOG": ("Alphabet",), "GOOGL": ("Alphabet",), "TSM": ("Taiwan Semiconductor",),
            "HUT": ("Hut 8",), "HEI": ("HEICO",), "UL": ("Unilever",), "SLAB": ("Silicon Labs",), "GS": ("Goldman Sachs",),
            "ORCL": ("Oracle",), "CM": ("CIBC",), "MFC": ("Manulife Investment Management",), "UAL": ("United Express",),
            "WFC": ("Wells Fargo",), "JPM": ("JPMorgan", "J.P. Morgan", "JP Morgan"), "MS": ("Morgan Stanley",)}
_WORD = re.compile(r"[\w&]+(?:[.'-][\w&]+)*")
_FILLER = r"(?:(?:the|a|an|\d[\d,.]*|one|two|three|four|five|six|seven|eight|nine|ten)\s+)?"
_LINK_BEFORE = re.compile(
    r"(?:\b(?:on|for|against|with|from|of|in|to|by|and|at|into|over|about|regarding|involving|behind|vs\.?|versus|"
    r"acquires?|buy[ys]?|sell[s]?|upgrades?|downgrades?|initiates?|approves?|sues?|summons?|probes?|says?|"
    r"raises?|lowers?|cuts?|adjusts?|lifts?|maintains?|reiterates?|highlights?|backs?|joins?|outbid\w*)\s+|[:\u2014\u2013-]\s*)"
    + r"(?:[A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*){0,3},\s+(?:and\s+)?)*" + _FILLER + r"$", re.I)
_US_EXCHANGE = r"(?:NYSE|NASDAQ|AMEX|NYSEARCA|NYSE\s*American|Nasdaq\w*|NYSEAmerican|BATS|CBOE)"
_FOREIGN_QUALIFIER = re.compile(
    r"\(\s*(?:SEHK|HKEX|HKG|LSE|LON|AIM|TSX|TSXV|CVE|ASX|SGX|NSE|BSE|KRX|KOSDAQ|TYO|TSE|XETRA|ETR|FRA|EPA|BIT|SWX|SIX|"
    r"STO|CPH|HEL|OSL|WSE|BMV|BVMF|JSE|NZE|SHA|SHE|TWSE|TPE)\s*:\s*[\w.]+\s*\)|"
    r"\(\s*[\w-]+\.(?:VN|SW|HK|L|TO|V|CN|NE|DE|F|PA|AS|MI|MC|ST|CO|HE|OL|AX|NZ|SI|KS|KQ|T|SS|SZ|TW|BO|NS|SA|MX|JK|BK|"
    r"IS|WA|VI|BR|LS|IR|SG|HA|MU|BE|DU|SR|QA|KL)\s*\)", re.I)
# "BlackRock Greater Europe Investment Trust plc ..." is a fund vehicle, not the manager.
_FUND_VEHICLE = re.compile(
    r"(?:\s+(?!(?i:launch|announc|file|open|close|plan|unveil|debut|introduc|list|add|start|name|expand|cut|"
    r"raise|sell|buy|seek|win|get|report|declare|say)\w*\b)[A-Z0-9][\w&.'-]*){0,6}\s+(?:Investment Trust|Income Trust|"
    r"Term Trust|Municipal|Closed-End|Income Fund|Opportunities Fund|Trust plc|Investment Fund)\b")
_EXEC_ELSEWHERE = re.compile(
    r"(?:['\u2019]s)?\s+(?:[A-Z][\w.]*\s+){0,4}(?:President|CEO|CFO|COO|CTO|Chair(?:man|woman)?|Executive|Director|Founder)\b"
    r"[^.]*?\b(?:Appointed|Named|Elected|Joins)\s+(?:to\s+)?(?:the\s+)?(?:[A-Z][\w&.-]*\s+){1,4}Board\b")
_LINK_AFTER = re.compile(
    r"(?:['\u2019]s\b|\s+(?:stock|shares?|reports?|wins?|gains?|rallies|falls?|announces?|holders?|"
    r"shareholders?|investors?|price target|rating|deal|takeover|merger|acquisition|buyout|bid|stake)\b|"
    r"-[A-Z][\w&.]*\s+(?:patent|dispute|deal|merger|lawsuit|case|partnership|talks|battle|feud)\b)", re.I)


def _words(name):
    words = _WORD.findall(_norm(name))
    if words and words[0].lower() == "the":
        words.pop(0)
    while words and (words[-1].lower() in _LEGAL_SUFFIXES or words[-1] in {"&", "and"}):
        words.pop()
    return words


def google_query(ticker):
    """Prefer the issuer name for symbols that double as ordinary words."""
    if len(ticker) == 1 or ticker in _COMMON_SYMBOL:
        name = company_names().get(ticker)
        if name:
            return f'"{name}" stock'
    return f'"{ticker}" stock'


@functools.lru_cache(maxsize=1)
def _names_by_brand():
    out = {}
    for tk, name in company_names().items():
        if words := _words(name):
            out.setdefault(words[0].lower(), []).append((tk, words))
    return out


class _Identity:
    """A brand word counts unless the text continues into another issuer's longer name.

    "Eaton" is ETN except in "Eaton Vance ..."; "Coca-Cola" is KO except in
    "Coca-Cola FEMSA ...". Longest registered name wins at the match position.
    """

    def __init__(self, pattern, competitors, lowercase_brand=False):
        self.pattern, self.competitors, self.lowercase_brand = pattern, competitors, lowercase_brand

    def search(self, text):
        for match in self.pattern.finditer(text):
            if match.group("brand") and match.group().islower() and not self.lowercase_brand:
                continue  # an ordinary word ("flex", "nova"), not the issuer
            if self.competitors is None or not self.competitors.match(text, match.start()):
                return match
        return None


def _key_regex(words):
    """Registered name words with their own punctuation: "T. Rowe", "M/I Homes", "HP Inc."."""
    return r"\W{0,3}".join(re.escape(w) for w in words)


def _name_key(words):
    """Leading words until the key has two words and five letters (so "M/I" grows to "M/I Homes")."""
    out = []
    for w in words:
        out.append(w)
        if len(out) >= 2 and sum(map(len, out)) >= 5:
            break
    return out


@functools.lru_cache(maxsize=None)
def _identity(tk):
    registered = company_names().get(tk, "")
    words = _words(registered)
    raw = _WORD.findall(_norm(registered))
    if raw and raw[0].lower() == "the":
        raw.pop(0)
    keys = [re.escape(k) for k in list(_ALIASES.get(tk, ())) + list(COMPANY_ALIASES.get(tk, ()))]
    brand, rivals = None, []
    if words:
        first = words[0]
        if len(words) > 1:
            keys.append(_key_regex(_name_key(words)))
        elif len(raw) > 1:
            # One-word names keep the next registered word: "Southern Company", "HP Inc.".
            keys.append(_key_regex(raw[:2]))
        short_ok = len(first) >= 3 or (len(first) == 2 and any(c.isdigit() for c in first))
        if short_ok and first.lower() not in _GENERIC and first.upper() not in _COMMON_SYMBOL:
            brand = first
            own = [w.lower() for w in words]
            rivals = sorted({" ".join(other[:2]) for o, other in _names_by_brand()[first.lower()]
                             if o != tk and len(other) > 1 and [w.lower() for w in other] != own
                             and " ".join(other[:2]).lower() != " ".join(own[:2])})
    # Brand words which are ambiguous without the rest of the registered name.
    ambiguous = {"block", "square", "key", "on", "meta", "gap", "dow"}
    keys = [k for k in keys if k.replace("\\", "").lower() not in ambiguous]
    if brand and brand.lower() in ambiguous:
        brand = None
    if tk in {"DOW", "GAP"}:
        keys.append({"DOW": r"Dow\ Inc", "GAP": r"Gap\ Inc"}[tk])
    name = "|".join(sorted(set(keys), key=len, reverse=True)) or r"(?!)"
    symbol = re.escape(tk)
    # Plain symbols that double as words/indicators need ticker markup. Explicit
    # exchange or cashtag forms work even for one-letter symbols.
    symbols = [rf"\(\s*(?:(?:NYSE|NASDAQ|AMEX|NYSEARCA)\s*:\s*)?{symbol}(?:\s*:\s*(?:NYSE|NASDAQ|AMEX|NYSEARCA))?\s*\)",
               rf"\${symbol}(?![\w.])"]
    if tk == "RBC":
        name = r"RBC Bearings"
    if tk == "EQT":
        # US gas producer and Swedish investment manager share the unqualified name.
        name = r"EQT Corp(?:oration)?"
        symbols = [r"\(\s*NYSE\s*:\s*EQT\s*\)"]
    if tk == "META":
        symbols.append(r"(?<!\w)Meta(?!\w)")
    if len(tk) >= 2 and tk not in _COMMON_SYMBOL:
        symbols.append(rf"(?<![\w.]){symbol}(?![\w.])")
    if brand and tk not in {"RBC", "EQT"}:
        # A lone brand word in lower case is an ordinary word (see _Identity.search).
        symbols.append(rf"(?<![\w&])(?P<brand>(?i:{re.escape(brand)}))(?![\w&])")
    competitors = re.compile("(?i:" + "|".join(re.escape(r) for r in rivals) + r")(?!\w)") if rivals else None
    if not brand or tk in {"RBC", "EQT"}:
        symbols.append(r"(?P<brand>(?!))")
    return _Identity(re.compile(rf"(?<!\w)(?i:{name})(?!\w)|" + "|".join(symbols)), competitors,
                     lowercase_brand=bool(brand) and brand.islower())


def subject_reason(ticker, headline, source="", summary=""):
    """Stable reason code; only 'issuer' and 'structured' qualify.

    Memoised: live readers re-screen the whole intraday ledger whenever it is
    rewritten, so repeated (ticker, headline, source) triples are free. Only
    clinical-trial records use the summary (the lead sponsor), so it is dropped
    from the key elsewhere.
    """
    if not (isinstance(source, str) and source.lower() == "clinicaltrials"):
        summary = ""
    try:
        return _cached_reason(ticker, headline, source, summary)
    except TypeError:  # unhashable input
        return _subject_reason(ticker, headline, source, summary)


@functools.lru_cache(maxsize=1 << 17)
def _cached_reason(ticker, headline, source, summary):
    return _subject_reason(ticker, headline, source, summary)


def _subject_reason(ticker, headline, source="", summary=""):
    if not isinstance(ticker, str) or not ticker.strip() or not isinstance(headline, str) or not headline.strip():
        return "missing_identity"
    tk = ticker.strip().upper()
    src = source.lower() if isinstance(source, str) else ""
    if src == "fed_rss":
        return "market_context"
    if src.startswith("sec_") or src in _STRUCTURED:
        return "structured"
    if src == "clinicaltrials":
        from signals.news.sources import _resolve_ticker_from_sponsor
        sponsor = summary.partition(" sponsor=")[2] if isinstance(summary, str) else ""
        return "structured" if _resolve_ticker_from_sponsor(sponsor) == tk else "unconfirmed_lead_sponsor"

    title = headline.strip()
    if src == "google_news_rss":
        title = title.rsplit(" - ", 1)[0]  # publisher attribution appended by RSS
        # Benzinga syndication adds a tagged instrument after the editorial title.
        title = re.sub(r"\s+-\s+[^-]+\((?:NASDAQ|NYSE|AMEX):[^)]+\)\s*$", "", title, flags=re.I)
    if (title.startswith("$") and title.endswith("$")) or _QUOTE.search(title) or re.match(r"^[A-Z.\-]+ Coverage - ", title):
        return "reference_page"
    if _ROUNDUP.search(title) or re.search(r"\b[A-Z]{1,5}(?:,\s*(?:and\s+)?[A-Z]{1,5}){2,}\b", title):
        return "roundup"  # including bare ticker lists: "(META, APP, ANET)", "ANT, NVDA, HOOD, BE In Focus"
    title = _norm(title) if not title.isascii() else title
    primary = _SECONDARY.split(title, maxsplit=1)[0]
    if not primary.strip() and "," in title:
        primary = title.split(",", 1)[1]  # "After X, <main clause>"
    identity = _identity(tk)
    match = identity.search(primary)
    if not match:
        late = identity.search(title) if primary != title else None
        if late and re.match(r"\s+(?:deal|takeover|acquisition|merger|buyout|bid)\b", title[late.end():], re.I):
            return "issuer"  # the named deal party: "... following reported Rhythm deal talks"
        return "secondary_mention" if late else "no_subject_evidence"
    if tk in _MARKET_CONTEXT and _MARKET_CONTEXT[tk].search(primary) and match.group().upper() == tk:
        return "market_context"
    prefix, suffix = primary[:match.start()], primary[match.end():]
    if re.search(r"\b(?:next|another|instead of|better than|competitor to)\s*$", prefix, re.I):
        return "comparison_reference"
    if match.group().upper() == tk and re.search(r"\b(?:TSX[V]?|LSE|ASX|OTC)\s*:\s*" + re.escape(tk) + r"\b", primary):
        return "foreign_listing"  # the same issuer's home listing still counts when its name is there
    if match.group().upper() == tk and _FOREIGN_QUALIFIER.search(primary):
        return "foreign_listing"  # "BYD (SEHK:1211)" is not Boyd Gaming
    if match.group("brand") and _FUND_VEHICLE.match(primary, match.end()):
        return "fund_vehicle"
    if re.match(r"-(?:backed|sponsored|owned|funded|supported)\b|\s+(?:support|backing|funding)\b", suffix, re.I):
        return "secondary_mention"  # a portfolio company's news ("Blackstone-backed X acquires Y")
    if tk in _BROKER and re.search(r"\b(?:forecasts?|outlook|projections?|survey)\b", suffix, re.I) and re.search(
            r"\b(?:growth|gdp|econom\w*|inflation|rates?|provincial|recession|consumer|housing)\b", suffix, re.I):
        return "research_provider"  # the bank's economists on the economy
    if _EXEC_ELSEWHERE.match(suffix):
        return "secondary_mention"  # its executive joins another company's board
    own_markup = re.match(r"(?:\s*,?\s*(?:Inc|Corp|Corporation|Ltd|plc|Co)\.?)*\s*\(\s*(?:" + _US_EXCHANGE
                          + r"\s*:\s*)?" + re.escape(tk) + r"\s*\)", suffix, re.I)

    if re.search(r"\b(?:NYSE|NASDAQ|AMEX|NYSEARCA)\s*:\s*[A-Z]", primary) and not any(
            sym.upper() == tk for sym in re.findall(r"(?:NYSE|NASDAQ|AMEX|NYSEARCA)\s*:\s*([A-Z.\-]+)", primary)):
        # Both named firms can be participants in an explicitly joint transaction.
        if not re.search(r"\b(?:merg\w*|acquir\w*|partner\w*|joint|collaborat\w*)\b", primary, re.I):
            return "foreign_symbol"
    if re.search(r"\b(?:former|late|family of)\s*$", prefix, re.I) and re.match(
            r"\s+(?:CEO|CFO|executive|director)\b", suffix, re.I):
        return "secondary_mention"
    if tk in _BROKER and re.match(r"\s+(?:names?|picks?|recommends?)\b", suffix, re.I):
        return "research_provider"
    if re.search(r"\b(?:on|via|using)\s*$", prefix, re.I) and re.match(
            r"\s+(?:marketplace|platform|app store)\b", suffix, re.I):
        return "secondary_mention"
    if re.search(r"\b(?:retire(?:ment|d)?|formerly)\s+(?:at|from)\s*$", prefix, re.I):
        return "secondary_mention"
    if tk in _BROKER and _RATING.search(primary):
        action = _ANALYST.search(primary)
        if ((action and match.end() <= action.start()) or
                re.search(r"\b(?:at|from|by|says?)\s*$", prefix, re.I)):
            return "research_provider"
    if (re.search(r"\b(?:certifi(?:ed|cation)|compatible)\b", suffix, re.I)
            and re.search(r"\b(?:receives?|earns?|wins?|gets?)\s*$", prefix, re.I)):
        return "secondary_mention"
    if re.match(r"\s+(?:projects?|forecasts?|predicts?)\b", suffix, re.I) and re.search(
            r"\b(?:global|world|commodity|market-wide|industry)\b", suffix, re.I):
        return "research_provider"
    if re.search(r"\b(?:supplier|partner|rival|customer)\s+of\s*$|\b(?:venue|held|hosted)\s+at\s*$|"
                 r"\b(?:production|produced|manufactured|made|built|fabricated)\s+(?:at|by)\s*$", prefix, re.I):
        return "secondary_mention"
    if re.match(r"\s+(?:supplier|rival|competitor|vendor|customer)\b", suffix, re.I):
        return "secondary_mention"
    # A late name in prose needs a grammatical link to the event. This avoids
    # crediting an incidental name, even when it carries ticker markup.
    if len(prefix.split()) >= 5 and not (own_markup or _LINK_BEFORE.search(prefix) or _LINK_AFTER.match(suffix)):
        return "unconfirmed_role"
    return "issuer"


ELIGIBLE = frozenset({"issuer", "structured"})


def subject_reasons(frame):
    """Classify using the original row order, including frames with duplicate indices."""
    return [subject_reason(t, h, s, summary) for t, h, s, summary in zip(
        frame["ticker"], frame["headline"], frame.get("source", repeat("")), frame.get("summary", repeat("")))]


def issuer_rows(frame):
    if frame.empty:
        return frame.copy()
    return frame.loc[[reason in ELIGIBLE for reason in subject_reasons(frame)]].copy()


def eligible_record_keys(records_path, *, tickers=None):
    """(record_id, TICKER) pairs in a records parquet that pass the policy.

    Reads identity columns only (plus the summary of clinical-trial rows, the
    one source whose proof lives there), so callers can filter derived stores
    keyed by record_id without loading article text.
    """
    import pandas as pd

    filters = [("ticker", "in", sorted({str(t).upper() for t in tickers}))] if tickers is not None else None
    df = pd.read_parquet(records_path, columns=["record_id", "ticker", "source", "headline"], filters=filters)
    trials = df["source"].eq("clinicaltrials")
    if trials.any():
        summary = pd.read_parquet(records_path, columns=["record_id", "summary"],
                                  filters=[("source", "==", "clinicaltrials")])
        df = df.merge(summary.drop_duplicates("record_id"), on="record_id", how="left")
    kept = issuer_rows(df)
    return set(zip(kept["record_id"].astype(str), kept["ticker"].astype(str).str.upper()))


def screen_collection(frame, *, archive_dir: Path, observed_at):
    """Keep rejected observations privately auditable without publishing them to scorers."""
    import pandas as pd
    from signals.news.schema import parquet_safe_causal_metadata

    reasons = pd.Series(subject_reasons(frame), index=frame.index, dtype="string")
    accepted = reasons.isin(ELIGIBLE)
    if not accepted.all():
        rejected = frame.loc[~accepted].assign(subject_reason=reasons[~accepted],
                                               subject_policy=VERSION, screened_at=observed_at)
        archive_dir.mkdir(parents=True, exist_ok=True)
        name = f"{pd.Timestamp(observed_at):%Y%m%dT%H%M%S}_{uuid4().hex}"
        tmp = archive_dir / f"{name}.tmp"
        parquet_safe_causal_metadata(rejected).to_parquet(tmp, index=False)
        tmp.replace(archive_dir / f"{name}.parquet")
    return frame.loc[accepted].copy()
