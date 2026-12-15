"""Reject news records whose ticker attribution is an artefact of the query.

`fetch_google_news_rss` queries Google for `"{ticker}" stock` and stamps every
result with that ticker. Nothing checks that the article is actually ABOUT that
company, so any ticker colliding with finance vocabulary collects systematic
false positives. RSI (Rush Street Interactive, NYSE:RSI) is the worst offender
in the live ledger — 9 of its 15 records on 2026-08-03 were about the Relative
Strength Index, a different listed instrument, or another company entirely:

    "How to Read and Analyze Stocks: P/E Ratio, RSI, Volume, and More"
    "These consumer staples stocks show weak RSI ahead of Q2 results (XLP:NYSEARCA)"
    "PayPal Shares Pause as Turnaround Momentum Collides With Overbought RSI"
    "Trend Tracker for (RSI.DB.F) (RSI.DB.F:CA)"        <- a Canadian debenture

Two structural rules, both deliberately conservative — no company-name map is
available in this repo, so the filter only rejects on POSITIVE evidence that the
headline is about something else, never on absence of evidence:

  A. Foreign symbol qualification (all tickers). The headline names one or more
     exchange-qualified symbols and none of them is ours.
  B. Ambiguous ticker in indicator context (curated list only). The ticker is a
     known finance term, the headline carries technical-indicator vocabulary or
     names a different ticker-shaped token, and nothing self-qualifies it as the
     company.

Anything not matching a rule is kept, so a legitimate headline with no explicit
symbol markup ("RSI Maintained by Wells Fargo -- Price Target Raised to $35")
survives.

Since 2026-12-10 a company-name map exists (Yahoo earnings + ticker profiles,
~97% of the universe), and three name rules use it:

  C. Ticker as a common word (all tickers). The ticker appears in the headline
     only as an ordinary word, never as the uppercase symbol: "Payments App"
     tagged APP, "Why You Should..." tagged YOU, "next week" tagged NEXT. A
     lowercase-only occurrence is rejected; a capitalised one is kept only when
     the company's own name is there too ("Meta to cut..." keeps META, "On
     Holding" does not keep ON). DOW and GAP also reject market usage ("Dow
     Jones", "shares gap up").
  D. Broker as subject (all tickers). "Truist Adjusts Price Target on Inspire
     Medical Systems" is about Inspire, not TFC.
  E. Explicit tags need the name (opt-in: ``require_company_name``). Feeds that
     tag a symbol rather than query one (Alpaca/fiscal.ai) collide with foreign
     listings: EFX on Enerflex, AM on Dassault Aviation, STC on Sangoma
     (2026-12-09). Kept only when the company name, an alias, or the uppercase
     symbol appears. A ticker with no name on file is kept (no evidence either way).
"""
from __future__ import annotations

import functools
import re
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
COMPANY_NAME_SOURCES: tuple[Path, ...] = (
    _REPO / "signals/news/data/processed/yahoo_earnings_events.parquet",
    _REPO / "signals/news/data/processed/ticker_profiles.parquet",
    _REPO / "signals/news/data/processed/ticker_profiles_theme_supplement.parquet",
)
#: Names headlines use instead of the first word of the legal name.
COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "GOOGL": ("Google",), "GOOG": ("Google",), "META": ("Facebook", "Instagram", "WhatsApp"),
    "AMZN": ("Amazon", "AWS"), "ON": ("onsemi",), "DIS": ("Disney",), "LLY": ("Lilly",),
    "TSM": ("TSMC",), "SMCI": ("Supermicro",), "BRK.B": ("Berkshire",), "BRK-B": ("Berkshire",),
    "XYZ": ("Block", "Square", "Cash App"), "HOOD": ("Robinhood",), "WMT": ("Walmart",),
    # brokers whose research desks headlines name differently from the legal name
    "BMO": ("BMO",), "TD": ("TD Cowen", "TD Securities"), "C": ("Citi",), "BAC": ("BofA", "Bank of America"),
    "RY": ("RBC Capital",), "KEY": ("KeyBanc",), "BNS": ("Scotiabank",),
    # trading names that differ from the legal name's first word (seen on Alpaca 2026-12-09)
    "PEGA": ("Pega",), "UNH": ("UnitedHealthcare",), "NU": ("Nubank",), "WAB": ("Wabtec",),
    "PHG": ("Philips",), "SAN": ("Santander",), "UWMC": ("United Wholesale",), "CRAI": ("Charles River Associates",),
    "PSKY": ("Paramount",), "SKYD": ("Paramount",),
}
_LEGAL_SUFFIXES = frozenset({"inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "holdings",
                             "holding", "group", "sa", "s.a", "nv", "n.v", "ag", "se", "lp", "llc", "trust"})
#: Market usages of tickers that are also a company's own name word.
_MARKET_CONTEXT: dict[str, re.Pattern] = {
    "DOW": re.compile(r"\bDow\s+(?:Jones|futures|industrials?|average|transports?|utilities)\b|\bthe\s+Dow\b",
                      re.IGNORECASE),
    "GAP": re.compile(r"\bgaps?\s+(?:up|down|higher|lower|fill|open)|\bgap(?:ped|ping)\b|"
                      r"\b(?:price|opening|earnings|bullish|bearish)\s+gap\b", re.IGNORECASE),
}
_ANALYST_VERB = re.compile(
    r"^\S+(?:\s+\S+){0,3}?\s+(?:adjusts|raises|lifts|boosts|hikes|cuts|lowers|trims|reduces|slashes|"
    r"initiates|resumes|reinstates|reiterates|maintains|upgrades|downgrades|assumes|starts|sets|"
    r"keeps|moves)\b", re.IGNORECASE)
_ANALYST_OBJECT = re.compile(
    r"\b(?:price\s+target|target\s+price|PT|rating|coverage|estimates?|outlook)\b[^.]*?\b(?:on|for|of)\s+(.+)$"
    r"|\b(?:initiates|resumes|reinstates|upgrades|downgrades)\s+(?!coverage\b)(.+?)\s+(?:at|to)\s+"
    r"(?:buy|sell|hold|neutral|overweight|underweight|outperform|underperform|market\s+perform|"
    r"equal[\s-]weight|sector\s+perform|peer\s+perform)\b",
    re.IGNORECASE)
_NAME_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.&'\-]*")

# Tickers that are also common finance/technical vocabulary. Only these are
# eligible for rule B; every other ticker is subject to rule A alone.
AMBIGUOUS_TICKERS: frozenset[str] = frozenset({
    # technical indicators / market jargon
    "RSI", "ATR", "MACD", "VWAP", "EPS", "PE", "PEG", "ROE", "ROI", "ROIC",
    "EV", "IV", "OI", "SMA", "EMA", "ADX", "CCI", "MFI", "OBV", "TTM",
    # macro / general finance
    "GDP", "CPI", "PPI", "FED", "IPO", "ETF", "REIT", "APR", "AUM", "NAV",
    # everyday English words that are also listed symbols
    "ALL", "ARE", "CAN", "FOR", "GO", "HAS", "IT", "NOW", "ON", "SO", "BE",
    "AI", "OR", "AN", "BY", "UP", "DD", "TRUE", "OPEN", "KEY", "LOVE", "CARS",
})

# Technical-analysis vocabulary. Presence alongside an ambiguous ticker is
# evidence the ticker is being used as an indicator, not as a company.
_INDICATOR_CONTEXT = re.compile(
    r"\b("
    r"overbought|oversold|relative\s+strength|moving\s+average|bollinger|"
    r"macd|stochastic|fibonacci|candlestick|chart\s+pattern|support\s+and\s+resistance|"
    r"p/?e\s+ratio|price[-\s]to[-\s]earnings|technical\s+(?:analysis|indicator|setup)|"
    r"how\s+to\s+(?:read|analyze|trade)|indicator[s]?\b|momentum\s+oscillator"
    r")\b",
    re.IGNORECASE,
)

# (NYSE:ABC) / (ABC:NYSEARCA) / (NASDAQ: ABC) / (RSI.DB.F:CA) — an explicitly
# qualified instrument reference. Captures both orderings.
_QUALIFIED_SYMBOL = re.compile(
    r"\(\s*([A-Z][A-Z0-9.\-]{0,14})\s*:\s*([A-Z][A-Z0-9.\-]{0,14})\s*\)"
)
# A bare parenthetical symbol: "Rush Street Interactive (RSI) Stock ..."
_BARE_PAREN_SYMBOL = re.compile(r"\(\s*([A-Z][A-Z0-9.\-]{0,14})\s*\)")
# Ticker-shaped standalone tokens, for rule B's "names another company" check.
_TICKER_TOKEN = re.compile(r"\b([A-Z]{2,5})\b")

# Uppercase tokens that are ticker-shaped but are never a company reference in a
# headline, so they must not trip rule B's "another ticker is named" check.
_TOKEN_STOPWORDS: frozenset[str] = frozenset({
    "A", "AN", "AND", "ARE", "AS", "AT", "BE", "BUT", "BY", "FOR", "FROM", "HAS",
    "HOW", "IN", "IS", "IT", "ITS", "MORE", "NEW", "NOT", "NOW", "OF", "ON", "OR",
    "OUR", "OUT", "SO", "THE", "THIS", "TO", "UP", "VS", "WE", "WHAT", "WHY",
    "WILL", "WITH", "YOU", "Q1", "Q2", "Q3", "Q4", "CEO", "CFO", "COO", "USA",
    "US", "UK", "EU", "AI", "IPO", "ETF", "NYSE", "NASDAQ", "NYSEARCA", "AMEX",
    "OTC", "TSX", "LSE", "SEC", "FDA", "FED", "GDP", "CPI", "EPS", "PE", "PT",
    "BUY", "SELL", "HOLD", "STOCK", "SHARES", "INC", "CORP", "LTD", "PLC", "CO",
    "DAILY", "FULL", "TODAY", "WEEK", "YEAR", "HERE", "WHATS", "MAY", "CAN",
})


def _symbols_in(headline: str) -> tuple[set[str], set[str]]:
    """(qualified_symbols, bare_parenthetical_symbols) found in the headline."""
    qualified: set[str] = set()
    for a, b in _QUALIFIED_SYMBOL.findall(headline):
        # Either ordering: (NYSE:RSI) or (XLP:NYSEARCA). Keep both sides; the
        # caller only asks "is our ticker among these", so extra entries are safe.
        qualified.update({a.upper(), b.upper()})
    bare = {m.upper() for m in _BARE_PAREN_SYMBOL.findall(headline)}
    return qualified, bare


_EXCHANGE_NAMES = frozenset({"NYSE", "NASDAQ", "NYSEARCA", "AMEX", "OTC", "OTCMKTS",
                             "TSX", "TSXV", "CSE", "LSE", "ASX", "CA", "US"})


@functools.lru_cache(maxsize=1)
def company_names() -> dict[str, str]:
    """ticker -> company name: latest Yahoo earnings name, else a profile name."""
    import pandas as pd

    names: dict[str, str] = {}
    for path in reversed(COMPANY_NAME_SOURCES):  # earlier sources overwrite later ones
        if not path.exists():
            continue
        try:
            if "yahoo" in path.name:
                df = pd.read_parquet(path, columns=["ticker", "company", "report_ts"]).dropna(subset=["company"])
                df = df.sort_values("report_ts").drop_duplicates("ticker", keep="last")
                pairs = zip(df["ticker"], df["company"])
            else:
                df = pd.read_parquet(path, columns=["ticker", "shortName", "longName"])
                pairs = zip(df["ticker"], df["longName"].fillna(df["shortName"]))
        except Exception:  # noqa: BLE001 - a missing/odd file only weakens the name rules
            continue
        for ticker, name in pairs:
            if isinstance(name, str) and name.strip():
                names[str(ticker).strip().upper()] = name.strip()
    return names


def _norm(text: str) -> str:
    """Straight apostrophes and no accents: 'Lowe\u2019s' -> "Lowe's", 'Mondel\u0113z' -> 'Mondelez'."""
    import unicodedata

    text = str(text or "").replace("\u2019", "'").replace("\u2018", "'")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def name_key(name: str) -> str | None:
    """First word of a legal name, skipping a leading "The": 'The Gap, Inc.' -> 'Gap'."""
    tokens = _NAME_TOKEN.findall(_norm(name))
    if tokens and tokens[0].lower() == "the":
        tokens = tokens[1:]
    return tokens[0].rstrip(".,'-") if tokens else None


@functools.lru_cache(maxsize=None)
def _name_keys(tk: str) -> tuple[str, ...]:
    """First name word, plus 'OpenText' for 'Open Text Corp' and 'CIBC' for 'Canadian
    Imperial Bank of Commerce' (initials of capitalised words, 3+ letters), plus aliases."""
    name = _norm(company_names().get(tk, ""))
    keys = [k for k in [name_key(name)] if k]
    tokens = [t.rstrip(".,") for t in _NAME_TOKEN.findall(name)]
    if tokens and tokens[0].lower() == "the":
        tokens = tokens[1:]
    words = [t for t in tokens if t.lower().rstrip(".") not in _LEGAL_SUFFIXES]
    if len(words) >= 2 and words[0][:1].isupper() and words[1][:1].isupper():
        keys.append(words[0] + words[1])
    initials = "".join(w[0] for w in words if w[:1].isupper())
    if len(initials) >= 3 and initials != tk:
        keys.append(initials)
    return tuple(dict.fromkeys(keys + list(COMPANY_ALIASES.get(tk, ()))))


def _contains_key(text: str, key: str, tk: str) -> bool:
    """Key present as a word. A key that IS the ticker as a plain word ('Meta', 'Dow', 'ON')
    must match its casing exactly; a lowercase brand ('lululemon', 'onsemi') matches in any
    casing; any other key ('SoFi', 'NVIDIA') in any casing except all-lowercase ('Sofi')."""
    if key.islower():  # brand-styled lowercase names are distinctive in any casing
        return re.search(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", text, re.IGNORECASE) is not None
    exact = key.upper() == tk and (key.isupper() or key.istitle())
    pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", 0 if exact else re.IGNORECASE)
    return any(exact or not m.group(0).islower() for m in pattern.finditer(text))


def name_evidence(ticker: str, headline: str) -> bool | None:
    """True/False: the company's name (or an alias) is / is not in the headline. None: no name on file."""
    tk = str(ticker or "").strip().upper()
    keys = _name_keys(tk)
    if not keys:
        return None
    text = _norm(headline)
    return any(_contains_key(text, key, tk) for key in keys)


def _uppercase_symbol_present(tk: str, text: str) -> bool:
    return (len(tk) >= 2 and tk not in _TOKEN_STOPWORDS
            and re.search(rf"(?<![A-Za-z0-9]){re.escape(tk)}(?![A-Za-z0-9])", text) is not None)


def _broker_is_subject(tk: str, text: str) -> bool:
    """'<Our name> Adjusts Price Target on <someone else>': the story is the other company."""
    if not _ANALYST_VERB.search(text):
        return False
    obj = _ANALYST_OBJECT.search(text)
    if obj is None:
        return False
    group = 1 if obj.group(1) is not None else 2
    target = obj.group(group).lstrip(" '\"")
    if " -- " in target:
        return False  # GuruFocus template "TYL Initiates Coverage On Guggenheim -- ...": broker comes second
    if not target[:1].isupper() or target.split(" ", 1)[0].lower() in {"the", "a", "an", "its", "strong", "weak"}:
        return False  # "cuts FY26 outlook on a 'rapid change in conditions'": no other company named
    head = text[: obj.start(group)]
    keys = _name_keys(tk)
    ours_first = any(re.match(rf"\s*(?:The\s+)?{re.escape(k)}(?![A-Za-z0-9])", head) for k in keys)
    return ours_first and not any(_contains_key(target, k, tk) for k in keys)


def classify(
    ticker: str,
    headline: str,
    *,
    strict_foreign_symbols: bool = False,
    require_company_name: bool = False,
) -> tuple[bool, str]:
    """(is_relevant, reason). reason is "ok" when the record is kept.

    `strict_foreign_symbols` also treats a BARE parenthetical symbol — "Truist
    Cuts Boston Scientific (BSX)'s Target", tagged TFC — as foreign evidence.
    Measured on the 18,605-record live ledger (2026-08-03): the default drops
    296 rows (1.59%) and leaves mega-caps at 0.0-0.3%; strict drops 877 (4.71%)
    and takes GOOG to 7.7%, AMZN 3.9%, AAPL 3.0%. Most of that extra is genuine
    misattribution, but some is a peer-mention article that does discuss our
    name. That is a signal-design judgement about what should count as a
    catalyst, not a bug, so it is OFF until someone evaluates it downstream.
    """
    tk = str(ticker or "").strip().upper()
    text = str(headline or "").strip()
    if not tk or not text:
        return True, "ok"

    qualified, bare = _symbols_in(text)
    self_qualified = tk in qualified or tk in bare

    # --- Rule A: the headline explicitly qualifies OTHER instruments, not ours.
    # Exchange names are not instruments, so ignore them when deciding whether
    # any real foreign symbol was named.
    candidates = (qualified | bare) if strict_foreign_symbols else qualified
    foreign_qualified = {s for s in candidates if s not in _EXCHANGE_NAMES and s != tk}
    if foreign_qualified and not self_qualified:
        return False, f"foreign_symbol_qualified:{','.join(sorted(foreign_qualified))}"

    text = _norm(text)
    # --- Rule D: a broker's name leads an analyst action on another company.
    if not self_qualified and _broker_is_subject(tk, text):
        return False, "broker_is_subject"

    upper_present = self_qualified or _uppercase_symbol_present(tk, text)
    evidence = name_evidence(tk, text)
    # --- Rule E (opt-in): an explicit tag must be backed by the name or the symbol.
    if require_company_name and not upper_present and evidence is False:
        return False, "company_name_absent"

    # --- Rule C: the ticker appears only as an ordinary word.
    if not upper_present and tk.isalpha():
        word = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tk)}(?![A-Za-z0-9])", re.IGNORECASE)
        hits = [m.group(0) for m in word.finditer(text)]
        if hits:
            context = _MARKET_CONTEXT.get(tk)
            if context is not None and context.search(text):
                return False, "ticker_word_in_market_context"
            if all(h.islower() for h in hits):
                return False, "ticker_as_common_word"
            if evidence is False:
                return False, "ticker_word_without_company_name"

    if tk not in AMBIGUOUS_TICKERS or self_qualified:
        return True, "ok"

    # --- Rule B (ambiguous tickers only, and only when nothing self-qualifies).
    if _INDICATOR_CONTEXT.search(text):
        return False, "ambiguous_ticker_in_indicator_context"

    other_tokens = {
        t for t in _TICKER_TOKEN.findall(text)
        if t != tk and t not in _TOKEN_STOPWORDS and t not in _EXCHANGE_NAMES
    }
    if other_tokens and tk in _TICKER_TOKEN.findall(text):
        # Our ambiguous ticker appears bare alongside another ticker-shaped
        # name, with nothing marking ours as the subject.
        return False, f"ambiguous_ticker_with_other_symbol:{','.join(sorted(other_tokens))}"

    return True, "ok"


def is_relevant(ticker: str, headline: str, **kw) -> bool:
    return classify(ticker, headline, **kw)[0]


#: Sources that TAG symbols (rule E applies) rather than being queried by ticker.
TAGGED_SOURCES: frozenset[str] = frozenset({"alpaca_news"})


def filter_frame(df, *, ticker_col: str = "ticker", headline_col: str = "headline",
                 reason_col: str | None = "ticker_relevance_reason",
                 strict_foreign_symbols: bool = False,
                 source_col: str = "source",
                 tagged_sources: frozenset[str] = TAGGED_SOURCES):
    """Drop query-artefact rows from a records frame. Returns (kept, dropped)."""
    if df is None or len(df) == 0 or ticker_col not in df or headline_col not in df:
        return df, df.iloc[0:0] if df is not None else df
    sources = df[source_col].astype(str) if source_col in df else [""] * len(df)
    verdicts = [classify(t, h, strict_foreign_symbols=strict_foreign_symbols,
                         require_company_name=src in tagged_sources)
                for t, h, src in zip(df[ticker_col], df[headline_col], sources)]
    keep = [v[0] for v in verdicts]
    dropped = df[[not k for k in keep]].copy()
    if reason_col and len(dropped):
        dropped[reason_col] = [v[1] for v, k in zip(verdicts, keep) if not k]
    return df[keep].copy(), dropped
