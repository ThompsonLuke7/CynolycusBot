"""Source adapters for company news APIs and SEC 8-K filings."""

from __future__ import annotations

import json
import os
import queue
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Callable, Iterable

import pandas as pd

from core.shared_universe.delisted import drop_delisted
from signals.news.config import SEC_ADMIN_DESCRIPTION_PATTERNS, SEC_ALPHA_FORMS, SEC_LOW_SIGNAL_FORMS
from signals.news.schema import records_from_frame


def load_env_file(path: str = ".env") -> None:
    """Load simple KEY=VALUE pairs without requiring python-dotenv."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw or raw.startswith("#") or "=" not in raw:
                continue
            key, value = raw.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def _json_url(url: str, timeout: int = 30) -> object:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _clean_tickers(tickers: Iterable[str]) -> list[str]:
    """Normalized tickers for a provider loop, minus delisted symbols.

    Every per-ticker provider in this module goes through here, so this is where
    a symbol that no longer trades (core/shared_universe/delisted_symbols.txt)
    is dropped before any request is made for it.
    """
    cleaned = [str(t).upper().replace("$", "").strip() for t in tickers if str(t).strip()]
    return drop_delisted(cleaned, context="signals.news.sources")


def is_alpha_relevant_sec_filing(row: pd.Series, wanted_forms: set[str]) -> bool:
    """Filter SEC submissions down to filings with plausible catalyst value."""
    form = str(row.get("form") or "").upper().strip()
    if form not in wanted_forms:
        return False
    if form in set(SEC_LOW_SIGNAL_FORMS):
        return False
    description = " ".join(
        str(row.get(field) or "")
        for field in ("primaryDocDescription", "primaryDocument", "items")
    ).lower()
    if any(pattern in description for pattern in SEC_ADMIN_DESCRIPTION_PATTERNS):
        return False
    if form == "6-K" and description.strip() in {"", "form 6-k", "6-k"}:
        return False
    return True


def fetch_finnhub_company_news(
    tickers: Iterable[str],
    *,
    start: str,
    end: str,
    api_key: str | None = None,
    min_interval_s: float = 1.1,
    max_retries: int = 2,
) -> pd.DataFrame:
    load_env_file()
    key = api_key or os.getenv("FINNHUB_API_KEY")
    if not key:
        return records_from_frame(pd.DataFrame(), source="finnhub")
    rows = []
    last_request = 0.0
    for ticker in _clean_tickers(tickers):
        elapsed = time.monotonic() - last_request
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        params = urllib.parse.urlencode({"symbol": ticker, "from": start, "to": end, "token": key})
        url = f"https://finnhub.io/api/v1/company-news?{params}"
        data = []
        for attempt in range(max_retries + 1):
            try:
                data = _json_url(url)
                break
            except Exception:
                if attempt >= max_retries:
                    data = []
                    break
                time.sleep(min_interval_s * (attempt + 2))
        last_request = time.monotonic()
        for item in data if isinstance(data, list) else []:
            rows.append(
                {
                    "ticker": ticker,
                    "timestamp": pd.to_datetime(item.get("datetime"), unit="s", utc=True),
                    "headline": item.get("headline"),
                    "summary": item.get("summary"),
                    "url": item.get("url"),
                    "source": "finnhub",
                    "source_id": str(item.get("id") or ""),
                }
            )
    return records_from_frame(pd.DataFrame(rows), source="finnhub")


def fetch_sec_filing_news(
    tickers: Iterable[str],
    *,
    start: str,
    end: str,
    forms: Iterable[str] = ("8-K",),
    include_archives: bool = True,
    full_text_limit: int = 0,
) -> pd.DataFrame:
    """Represent alpha-relevant SEC filings as timestamped catalyst records."""
    load_env_file()
    from signals.events.forward_guidance.data.sec_client import SecClient, SecFiling

    sec = SecClient()
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    wanted_forms = {str(form).upper().strip() for form in forms if str(form).strip()}
    ticker_list = _clean_tickers(tickers)
    try:
        ticker_map = sec.company_tickers()
    except Exception:
        ticker_map = pd.DataFrame(columns=["ticker", "cik_str"])
    cik_by_ticker = {
        str(row.ticker).upper(): str(row.cik_str)
        for row in ticker_map.itertuples(index=False)
        if str(getattr(row, "ticker", "")).strip() and str(getattr(row, "cik_str", "")).strip()
    }
    rows = []
    for ticker in ticker_list:
        try:
            cik = cik_by_ticker.get(ticker)
            if not cik:
                continue
            recent = sec.all_submission_filings(cik, include_archives=include_archives)
        except Exception:
            continue
        if recent.empty:
            continue
        recent["filingDate"] = pd.to_datetime(recent["filingDate"], errors="coerce")
        recent["form"] = recent["form"].astype(str).str.upper().str.strip()
        mask = recent["form"].isin(wanted_forms) & recent["filingDate"].between(start_ts, end_ts)
        filtered = recent.loc[mask].copy()
        if len(wanted_forms) > 1:
            filtered = filtered.loc[filtered.apply(is_alpha_relevant_sec_filing, axis=1, wanted_forms=wanted_forms)]
        for _, row in filtered.iterrows():
            body = ""
            url = ""
            form = str(row.get("form") or "").upper().strip()
            accession = str(row.get("accessionNumber") or "")
            # Always capture the primary-document URL — it's cheap and required
            # for downstream EX-99 exhibit enrichment. Only download the full
            # text when explicitly requested.
            try:
                filing = SecFiling(
                    cik=cik,
                    accession_number=accession,
                    filing_date=str(row.get("filingDate").date()),
                    form=form,
                    primary_document=str(row.get("primaryDocument")),
                    description=row.get("primaryDocDescription"),
                )
                url = filing.document_url
                if int(full_text_limit or 0) > 0:
                    body = sec.download_filing_text(filing)[: int(full_text_limit)]
            except Exception:
                body = ""
            rows.append(
                {
                    "ticker": ticker,
                    "timestamp": row["filingDate"],
                    "headline": f"{ticker} files {form}",
                    "summary": row.get("primaryDocDescription") or form,
                    "body": body,
                    "url": url,
                    "source": f"sec_{form.lower().replace(' ', '_').replace('/', '_')}",
                    "source_id": accession,
                }
            )
    return records_from_frame(pd.DataFrame(rows), source="sec_8k")


def fetch_sec_8k_news(
    tickers: Iterable[str],
    *,
    start: str,
    end: str,
    include_archives: bool = True,
    full_text_limit: int = 0,
) -> pd.DataFrame:
    return fetch_sec_filing_news(
        tickers,
        start=start,
        end=end,
        forms=("8-K",),
        include_archives=include_archives,
        full_text_limit=full_text_limit,
    )


def fetch_sec_alpha_filings(
    tickers: Iterable[str],
    *,
    start: str,
    end: str,
    include_archives: bool = True,
    full_text_limit: int = 0,
) -> pd.DataFrame:
    return fetch_sec_filing_news(
        tickers,
        start=start,
        end=end,
        forms=SEC_ALPHA_FORMS,
        include_archives=include_archives,
        full_text_limit=full_text_limit,
    )


def fetch_alpaca_news(
    tickers: Iterable[str] | None,
    *,
    start: datetime,
    end: datetime,
    client=None,
) -> pd.DataFrame:
    """Market-wide news from Alpaca's free news API, one row per (item, tagged symbol).

    One call returns every item in [start, end] for all symbols (~1,500 a day,
    ~2 s), so polling it each minute costs one request: the whole universe
    without a per-ticker loop. Symbols are TAGS (fiscal.ai), not query hits,
    and they collide with foreign listings (EFX on Enerflex), so callers must
    screen candidates through ``signals.news.subject`` before using them.
    ``timestamp`` is the item's created_at; it can trail the tape (an APP item
    stamped 15:02 on 2026-12-09 for a 13:19 drop), never lead it.
    """
    from alpaca.data.requests import NewsRequest

    if client is None:
        from alpaca.data.historical.news import NewsClient

        from core.API.Alpaca_API.core.config import AlpacaConfig

        cfg = AlpacaConfig.from_env()
        client = NewsClient(api_key=cfg.key_id, secret_key=cfg.secret_key)
    response = client.get_news(NewsRequest(start=start, end=end, limit=None, include_content=False))
    items = response.data.get("news", []) if hasattr(response, "data") else getattr(response, "news", [])
    wanted = None if tickers is None else {str(t).strip().upper() for t in tickers}
    observed = pd.Timestamp.now(tz="UTC")
    rows = []
    for item in items:
        for symbol in item.symbols or ():
            symbol = str(symbol).strip().upper()
            if wanted is not None and symbol not in wanted:
                continue
            rows.append({
                "ticker": symbol,
                "timestamp": pd.Timestamp(item.created_at).tz_convert("UTC"),
                "published_at": pd.Timestamp(item.created_at).tz_convert("UTC"),
                "observed_at": observed,
                "headline": (item.headline or "").strip(),
                "summary": (item.summary or "").strip(),
                "url": item.url or "",
                "source": "alpaca_news",
                "source_record_id": str(item.id),
                "publisher": item.source or "",
            })
    return records_from_frame(pd.DataFrame(rows), source="alpaca_news")


# ---------------------------------------------------------------------------
# Free sources (no API key required)
# ---------------------------------------------------------------------------


def fetch_yfinance_news(
    tickers: Iterable[str],
    *,
    start: str | None = None,
    end: str | None = None,
    max_per_ticker: int = 50,
    min_interval_s: float = 0.5,
) -> pd.DataFrame:
    """Pull news per ticker from Yahoo Finance via yfinance.Ticker(t).news.

    No API key needed. Returns ~10-50 articles per ticker covering recent months.
    """
    try:
        import yfinance as yf
    except ImportError:
        return records_from_frame(pd.DataFrame(), source="yfinance")

    start_ts = pd.Timestamp(start, tz="UTC") if start else None
    end_ts = (pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)) if end else None
    rows: list[dict] = []
    last_request = 0.0
    for ticker in _clean_tickers(tickers):
        elapsed = time.monotonic() - last_request
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        try:
            news = yf.Ticker(ticker).news or []
        except Exception:
            news = []
        last_request = time.monotonic()
        for item in news[:max_per_ticker]:
            content = item.get("content") or item
            title = content.get("title") or item.get("title")
            if not title:
                continue
            pub = (
                content.get("pubDate")
                or content.get("displayTime")
                or item.get("providerPublishTime")
            )
            if pub is None:
                continue
            ts = pd.to_datetime(pub, utc=True, errors="coerce", unit="s" if isinstance(pub, (int, float)) else None)
            if pd.isna(ts):
                ts = pd.to_datetime(pub, utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            if start_ts is not None and ts < start_ts:
                continue
            if end_ts is not None and ts > end_ts:
                continue
            summary = content.get("summary") or content.get("description") or item.get("summary") or ""
            url = (
                (content.get("canonicalUrl") or {}).get("url")
                or (content.get("clickThroughUrl") or {}).get("url")
                or item.get("link")
                or ""
            )
            provider_obj = content.get("provider") or {}
            provider = provider_obj.get("displayName") if isinstance(provider_obj, dict) else str(provider_obj)
            rows.append(
                {
                    "ticker": ticker,
                    "timestamp": ts,
                    "headline": title,
                    "summary": summary,
                    "url": url,
                    "source": "yfinance",
                    "source_id": str(item.get("id") or item.get("uuid") or ""),
                    "publisher": provider or "",
                }
            )
    return records_from_frame(pd.DataFrame(rows), source="yfinance")


def fetch_google_news_rss(
    tickers: Iterable[str],
    *,
    start: str | None = None,
    end: str | None = None,
    max_per_ticker: int = 80,
    query_template: str | None = None,
    min_interval_s: float = 1.0,
    timeout: int = 20,
    workers: int = 8,
) -> pd.DataFrame:
    """Pull headlines per ticker from Google News RSS.

    No API key needed. Google News indexes PR Newswire, GlobeNewswire, Reuters,
    Bloomberg, Benzinga, and most major financial press, so this single source
    substitutes for several direct RSS subscriptions.

    Tickers are fetched concurrently across ``workers`` threads behind a single
    global rate limiter: ``min_interval_s`` is the minimum spacing between request
    *starts* across all workers (so the request rate is unchanged, ~1/interval),
    but slow/timeout requests no longer serialize the whole run — which is what
    made the full-universe nightly pull take hours. At the universe scale, pass a
    smaller ``min_interval_s`` (e.g. 0.2 → ~5 req/s) to actually shrink wall time.
    """
    import threading
    import xml.etree.ElementTree as ET
    from concurrent.futures import ThreadPoolExecutor

    start_ts = pd.Timestamp(start, tz="UTC") if start else None
    end_ts = (pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)) if end else None

    clean = _clean_tickers(tickers)
    if not clean:
        return records_from_frame(pd.DataFrame([]), source="google_news_rss")

    # Shared global rate limiter: each call reserves the next time slot, so total
    # request starts are spaced by >= min_interval_s no matter how many workers.
    _rl_lock = threading.Lock()
    _next_slot = [0.0]

    def _throttle() -> None:
        if min_interval_s <= 0:
            return
        with _rl_lock:
            now = time.monotonic()
            wait = max(0.0, _next_slot[0] - now)
            _next_slot[0] = max(now, _next_slot[0]) + min_interval_s
        if wait > 0:
            time.sleep(wait)

    from signals.news.subject import google_query

    def _fetch_one(ticker: str) -> list[dict]:
        _throttle()
        query = urllib.parse.quote(query_template.format(ticker=ticker) if query_template is not None else google_query(ticker))
        url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CynolycusBot research)"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                xml_text = resp.read().decode("utf-8", errors="ignore")
        except Exception:
            return []
        if not xml_text:
            return []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []
        out: list[dict] = []
        for it in root.findall(".//item")[:max_per_ticker]:
            title_el = it.find("title")
            link_el = it.find("link")
            pub_el = it.find("pubDate")
            src_el = it.find("source")
            desc_el = it.find("description")
            if title_el is None or pub_el is None:
                continue
            ts = pd.to_datetime(pub_el.text, utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            if start_ts is not None and ts < start_ts:
                continue
            if end_ts is not None and ts > end_ts:
                continue
            out.append(
                {
                    "ticker": ticker,
                    "timestamp": ts,
                    "headline": (title_el.text or "").strip(),
                    "summary": (desc_el.text or "").strip() if desc_el is not None else "",
                    "url": (link_el.text or "").strip() if link_el is not None else "",
                    "source": "google_news_rss",
                    "source_id": (link_el.text or "")[:200] if link_el is not None else "",
                    "publisher": (src_el.text or "").strip() if src_el is not None else "",
                }
            )
        return out

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for result in pool.map(_fetch_one, clean):
            rows.extend(result)
    return records_from_frame(pd.DataFrame(rows), source="google_news_rss")


def enrich_sec_8k_ex99_text(
    records: pd.DataFrame,
    *,
    max_chars: int = 30000,
    min_interval_s: float = 0.15,
    timeout: int = 20,
    item_filter: tuple[str, ...] | None = ("2.02", "7.01", "8.01"),
) -> pd.DataFrame:
    """Download the EX-99 press-release exhibit attached to 8-K filings and
    populate the ``body`` field with stripped text.

    This is the free path to actual earnings prepared remarks and guidance
    language: 8-K Item 2.02 (Results of Operations) almost always attaches the
    earnings release as EX-99.1, which contains revenue, EPS, guidance, and
    management commentary in plain prose.
    """
    if records.empty:
        return records

    from bs4 import BeautifulSoup  # type: ignore

    out = records.copy()
    needs_body = (out["source"].astype(str).eq("sec_8-k")) & (out["body"].fillna("").str.len() < 200)
    targets = out.loc[needs_body].copy()
    if targets.empty:
        return out

    last_request = 0.0
    headers = {"User-Agent": "CynolycusBot research@example.com"}

    def _filing_index(accession: str, cik: str) -> str | None:
        acc_no = accession.replace("-", "")
        return f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=8-K&dateb=&owner=include&count=10&action=getcompany"

    def _get(url: str) -> str:
        nonlocal last_request
        elapsed = time.monotonic() - last_request
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                txt = resp.read().decode("utf-8", errors="ignore")
        except Exception:
            txt = ""
        last_request = time.monotonic()
        return txt

    updated = 0
    for idx, row in targets.iterrows():
        url = str(row.get("url") or "")
        if not url:
            continue
        # url points to the primary 8-K document; the EX-99 lives in the same accession folder
        # derive the index URL by replacing the primary doc filename with 'index.json'
        try:
            parts = url.rsplit("/", 1)
            base = parts[0]
            index_json_url = f"{base}/index.json"
        except Exception:
            continue
        index_text = _get(index_json_url)
        if not index_text:
            continue
        try:
            index_obj = json.loads(index_text)
            items = index_obj.get("directory", {}).get("item", [])
        except Exception:
            continue
        # Match common EX-99 naming variants. Skip images and ancillary files
        # so we don't grab the company logo or XBRL bookkeeping.
        ex99_substrings = ("ex99", "ex-99", "ex_99", "exhibit99", "exhibit-99", "exhibit_99")
        skip_ext = {".jpg", ".jpeg", ".png", ".gif", ".xml", ".xsd", ".css", ".js", ".zip", ".xlsx"}
        candidates = []
        for it in items:
            name = str(it.get("name", "") or "")
            lower = name.lower()
            if any(lower.endswith(ext) for ext in skip_ext):
                continue
            if not any(s in lower for s in ex99_substrings):
                continue
            try:
                size = int(it.get("size") or 0)
            except (TypeError, ValueError):
                size = 0
            # Prefer ex99.1 (earnings press release) over .2 or .3
            sub_idx = 1 if any(s in lower for s in ("ex991", "ex99-1", "ex99_1", "exhibit991", "exhibit-99-1", "exhibit99-1", "exhibit_99-1")) else 9
            candidates.append((sub_idx, -size, name))
        if not candidates:
            continue
        candidates.sort()
        chosen = candidates[0][2]
        doc_url = f"{base}/{chosen}"
        doc_text = _get(doc_url)
        if not doc_text:
            continue
        if doc_text.lstrip().lower().startswith("<"):
            try:
                soup = BeautifulSoup(doc_text, "html.parser")
                text = soup.get_text(separator=" ", strip=True)
            except Exception:
                text = doc_text
        else:
            text = doc_text
        text = " ".join(text.split())[:max_chars]
        if not text:
            continue
        out.at[idx, "body"] = text
        if "text" in out.columns:
            existing = str(out.at[idx, "text"] or "")
            out.at[idx, "text"] = (existing + " " + text).strip()[: max_chars + 500]
        updated += 1

    out.attrs["ex99_enriched_count"] = updated
    return out


# ---------------------------------------------------------------------------
# Federal Reserve press releases (FOMC statements, speeches, rate decisions)
# ---------------------------------------------------------------------------


def fetch_fed_press_releases(
    *,
    start: str | None = None,
    end: str | None = None,
    max_items: int = 200,
    timeout: int = 20,
) -> pd.DataFrame:
    """Pull all Federal Reserve press releases via the public RSS feed.

    No key, no rate limit (light per-day usage expected). Each release becomes
    a market-wide catalyst with ``ticker='SPY'`` so it joins the same schema as
    company news (FOMC statements move SPY/QQQ/IWM in lockstep).
    """
    import xml.etree.ElementTree as ET

    url = "https://www.federalreserve.gov/feeds/press_all.xml"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CynolycusBot research)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return records_from_frame(pd.DataFrame(), source="fed_rss")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return records_from_frame(pd.DataFrame(), source="fed_rss")

    start_ts = pd.Timestamp(start, tz="UTC") if start else None
    end_ts = (pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)) if end else None
    rows: list[dict] = []
    for item in root.findall(".//item")[:max_items]:
        title_el = item.find("title")
        link_el = item.find("link")
        pub_el = item.find("pubDate")
        desc_el = item.find("description")
        if title_el is None or pub_el is None:
            continue
        ts = pd.to_datetime(pub_el.text, utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        if start_ts is not None and ts < start_ts:
            continue
        if end_ts is not None and ts > end_ts:
            continue
        headline = (title_el.text or "").strip()
        rows.append(
            {
                "ticker": "SPY",  # market-wide proxy
                "timestamp": ts,
                "headline": headline,
                "summary": (desc_el.text or "").strip() if desc_el is not None else "",
                "url": (link_el.text or "").strip() if link_el is not None else "",
                "source": "fed_rss",
                "source_id": (link_el.text or "")[:200] if link_el is not None else "",
            }
        )
    return records_from_frame(pd.DataFrame(rows), source="fed_rss")


# ---------------------------------------------------------------------------
# OpenFDA — drug approvals, applications, recalls
# ---------------------------------------------------------------------------

# Conservative manual map of public-biotech sponsor names -> ticker. Expanded
# at runtime via the universe-config file when present (one company per line:
# "Sponsor Display Name=TICKER").
_FDA_SPONSOR_TICKER_HINTS: dict[str, str] = {
    "pfizer": "PFE",
    "moderna": "MRNA",
    "biontech": "BNTX",
    "regeneron": "REGN",
    "vertex": "VRTX",
    "gilead": "GILD",
    "amgen": "AMGN",
    "biogen": "BIIB",
    "novartis": "NVS",
    "astrazeneca": "AZN",
    "glaxosmithkline": "GSK",
    "sanofi": "SNY",
    "merck": "MRK",
    "eli lilly": "LLY",
    "lilly": "LLY",
    "bristol myers": "BMY",
    "bristol-myers": "BMY",
    "johnson & johnson": "JNJ",
    "abbvie": "ABBV",
    "alnylam": "ALNY",
    "ionis": "IONS",
    "incyte": "INCY",
    "alkermes": "ALKS",
    "horizon therapeutics": "HZNP",
    "neurocrine": "NBIX",
    "exelixis": "EXEL",
    "blueprint medicines": "BPMC",
    "ultragenyx": "RARE",
    "intra-cellular": "ITCI",
    "sarepta": "SRPT",
    "vera therapeutics": "VERA",
    "wolfspeed": "WOLF",
}


def _resolve_ticker_from_sponsor(name: str) -> str | None:
    if not name:
        return None
    nl = name.lower()
    for needle, ticker in _FDA_SPONSOR_TICKER_HINTS.items():
        if re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", nl):
            return ticker
    return None


def fetch_openfda_drug_approvals(
    *,
    start: str | None = None,
    end: str | None = None,
    limit: int = 1000,
    min_interval_s: float = 0.6,
    timeout: int = 30,
) -> pd.DataFrame:
    """OpenFDA drugsfda endpoint — drug application approvals.

    Free, no key required (rate-limited to 240/min/IP unauthenticated).
    Returns one record per application action (approval, supplement, etc.)
    that we could map to a public-biotech ticker via sponsor name.
    """
    rows: list[dict] = []
    page_size = 100
    skip = 0
    last_request = 0.0
    start_dt = pd.Timestamp(start).date() if start else pd.Timestamp("2023-01-01").date()
    end_dt = pd.Timestamp(end).date() if end else pd.Timestamp.today().date()

    search = f"submissions.submission_status_date:[{start_dt.strftime('%Y%m%d')}+TO+{end_dt.strftime('%Y%m%d')}]"
    while skip < limit:
        elapsed = time.monotonic() - last_request
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        url = f"https://api.fda.gov/drug/drugsfda.json?search={search}&limit={page_size}&skip={skip}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CynolycusBot research@example.com"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
        except Exception:
            break
        last_request = time.monotonic()
        results = data.get("results", []) if isinstance(data, dict) else []
        if not results:
            break
        for r in results:
            sponsor = str(r.get("sponsor_name") or "")
            ticker = _resolve_ticker_from_sponsor(sponsor)
            if not ticker:
                continue
            products = r.get("products") or []
            brand = ""
            if products:
                brand = str((products[0] or {}).get("brand_name") or "")
            for sub in r.get("submissions") or []:
                status = str(sub.get("submission_status") or "")
                status_date = sub.get("submission_status_date") or ""
                if not status_date:
                    continue
                try:
                    ts = pd.to_datetime(status_date, format="%Y%m%d", utc=True)
                except Exception:
                    continue
                # OpenFDA's search filter is unreliable for date ranges; post-filter here.
                if ts.date() < start_dt or ts.date() > end_dt:
                    continue
                rows.append(
                    {
                        "ticker": ticker,
                        "timestamp": ts,
                        "headline": f"FDA {status}: {brand or r.get('application_number', 'application')} ({sponsor})".strip(),
                        "summary": f"Application {r.get('application_number','')} sponsor={sponsor} class={sub.get('submission_class_code_description','')}",
                        "url": f"https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo={r.get('application_number','')}",
                        "source": "openfda",
                        "source_id": f"{r.get('application_number','')}-{sub.get('submission_number','')}-{status_date}",
                    }
                )
        skip += page_size
        if len(results) < page_size:
            break
    return records_from_frame(pd.DataFrame(rows), source="openfda")


# ---------------------------------------------------------------------------
# ClinicalTrials.gov v2 API — biotech trial status changes
# ---------------------------------------------------------------------------


def fetch_clinicaltrials_updates(
    tickers: Iterable[str] | None = None,
    *,
    start: str | None = None,
    end: str | None = None,
    page_size: int = 100,
    max_pages: int = 50,
    min_interval_s: float = 0.5,
    timeout: int = 30,
) -> pd.DataFrame:
    """ClinicalTrials.gov v2 API — recently updated trials by sponsor.

    Free, no key required. Optionally restrict to known biotech sponsors
    via the _FDA_SPONSOR_TICKER_HINTS reverse mapping.
    """
    target_sponsors = {
        ticker: sponsor for sponsor, ticker in _FDA_SPONSOR_TICKER_HINTS.items()
    }
    selected_tickers = (
        {t.upper() for t in (tickers or [])} & set(target_sponsors)
    ) or set(target_sponsors)

    rows: list[dict] = []
    last_request = 0.0
    start_str = (start or "2023-01-01")
    end_str = end or pd.Timestamp.today().strftime("%Y-%m-%d")

    for ticker in selected_tickers:
        sponsor_name = target_sponsors.get(ticker)
        if not sponsor_name:
            continue
        next_token = None
        for page in range(max_pages):
            elapsed = time.monotonic() - last_request
            if elapsed < min_interval_s:
                time.sleep(min_interval_s - elapsed)
            params = {
                "query.spons": sponsor_name,
                "filter.advanced": f"AREA[LastUpdatePostDate]RANGE[{start_str},{end_str}]",
                "pageSize": str(page_size),
                "fields": "NCTId,BriefTitle,OverallStatus,Phase,LeadSponsorName,LastUpdatePostDate,PrimaryCompletionDate,StudyType",
            }
            if next_token:
                params["pageToken"] = next_token
            url = "https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(params)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "CynolycusBot research@example.com"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read())
            except Exception:
                break
            last_request = time.monotonic()
            studies = data.get("studies") if isinstance(data, dict) else None
            if not studies:
                break
            for st in studies:
                ps = (st.get("protocolSection") or {})
                ident = (ps.get("identificationModule") or {})
                status = (ps.get("statusModule") or {})
                sponsor = (ps.get("sponsorCollaboratorsModule") or {})
                lead_name = (sponsor.get("leadSponsor") or {}).get("name", "")
                if _resolve_ticker_from_sponsor(lead_name) != ticker:
                    continue
                design = (ps.get("designModule") or {})
                last_update = (status.get("lastUpdatePostDateStruct") or {}).get("date")
                if not last_update:
                    continue
                try:
                    ts = pd.to_datetime(last_update, utc=True)
                except Exception:
                    continue
                phase = ", ".join((design.get("phases") or [])) or "n/a"
                overall_status = status.get("overallStatus") or ""
                title = ident.get("briefTitle") or ""
                nct = ident.get("nctId") or ""
                rows.append(
                    {
                        "ticker": ticker,
                        "timestamp": ts,
                        "headline": f"Trial {nct} {overall_status}: {title}",
                        "summary": f"Phase={phase} sponsor={(sponsor.get('leadSponsor') or {}).get('name', '')}",
                        "url": f"https://clinicaltrials.gov/study/{nct}",
                        "source": "clinicaltrials",
                        "source_id": f"{nct}-{last_update}",
                    }
                )
            next_token = data.get("nextPageToken") if isinstance(data, dict) else None
            if not next_token:
                break
    return records_from_frame(pd.DataFrame(rows), source="clinicaltrials")


# ---------------------------------------------------------------------------
# yfinance options chain — unusual-flow detection
# ---------------------------------------------------------------------------


def fetch_yfinance_unusual_options_activity(
    tickers: Iterable[str],
    *,
    sigma_threshold: float = 3.0,
    min_interval_s: float = 0.5,
) -> pd.DataFrame:
    """Snapshot of today's options chain per ticker, flagging strikes whose
    volume is >sigma_threshold * historical-baseline-OI.

    No key; uses yfinance. Generates one record per unusual strike. Best run
    daily after the close — pairs naturally with a daily cron.
    """
    try:
        import yfinance as yf
    except ImportError:
        return records_from_frame(pd.DataFrame(), source="yf_options_flow")

    rows: list[dict] = []
    last_request = 0.0
    today = pd.Timestamp.utcnow().normalize()
    for ticker in _clean_tickers(tickers):
        elapsed = time.monotonic() - last_request
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        try:
            t = yf.Ticker(ticker)
            expiries = t.options or []
        except Exception:
            expiries = []
        last_request = time.monotonic()
        unusual_strikes: list[dict] = []
        for exp in expiries[:6]:  # nearest 6 expiries — where flow concentrates
            try:
                chain = t.option_chain(exp)
            except Exception:
                continue
            for side, df in (("call", chain.calls), ("put", chain.puts)):
                if df is None or df.empty:
                    continue
                df = df.copy()
                # Heuristic: volume > sigma_threshold * sqrt(OI). Rough proxy
                # for unusual activity since we don't have a historical baseline
                # in a single snapshot.
                df["volume"] = df["volume"].fillna(0)
                df["openInterest"] = df["openInterest"].fillna(0)
                df["impliedVolatility"] = df["impliedVolatility"].fillna(0)
                df["lastPrice"] = df["lastPrice"].fillna(0)
                df["strike"] = df["strike"].fillna(0)
                df["expected"] = (df["openInterest"].clip(lower=1) ** 0.5) * sigma_threshold
                hits = df[df["volume"] > df["expected"]]
                for _, row in hits.iterrows():
                    unusual_strikes.append(
                        {
                            "side": side,
                            "expiry": exp,
                            "strike": float(row["strike"]),
                            "volume": int(row["volume"]),
                            "oi": int(row["openInterest"]),
                            "iv": float(row["impliedVolatility"]),
                            "last": float(row["lastPrice"]),
                        }
                    )
        if not unusual_strikes:
            continue
        # Aggregate into a single record per ticker per day
        call_premium = sum(s["volume"] * s["last"] * 100 for s in unusual_strikes if s["side"] == "call")
        put_premium = sum(s["volume"] * s["last"] * 100 for s in unusual_strikes if s["side"] == "put")
        bias = "bullish" if call_premium > put_premium * 1.5 else ("bearish" if put_premium > call_premium * 1.5 else "mixed")
        headline = (
            f"Unusual options activity ({bias}): "
            f"{sum(s['volume'] for s in unusual_strikes):,} contracts across "
            f"{len(unusual_strikes)} strikes; call premium ${call_premium:,.0f} put premium ${put_premium:,.0f}"
        )
        rows.append(
            {
                "ticker": ticker,
                "timestamp": today,
                "headline": headline,
                "summary": json.dumps(unusual_strikes[:20]),
                "url": f"https://finance.yahoo.com/quote/{ticker}/options",
                "source": "yf_options_flow",
                "source_id": f"{ticker}-{today.strftime('%Y%m%d')}",
            }
        )
    return records_from_frame(pd.DataFrame(rows), source="yf_options_flow")


# ---------------------------------------------------------------------------
# Financial Modeling Prep — earnings call transcripts
# ---------------------------------------------------------------------------


def fetch_fmp_earnings_transcripts(
    tickers: Iterable[str],
    *,
    api_key: str | None = None,
    year: int | None = None,
    quarter: int | None = None,
    max_per_ticker: int = 8,
    min_interval_s: float = 0.4,
    timeout: int = 30,
) -> pd.DataFrame:
    """Read full calls from FMP Stable with a first-observed timestamp per response."""
    load_env_file()
    key = api_key or os.getenv("FMP_API_KEY")
    if not key:
        raise ValueError("FMP transcripts were requested but FMP_API_KEY is missing")

    last_request = 0.0

    def request(endpoint: str, **params) -> list[dict]:
        nonlocal last_request
        delay = min_interval_s - (time.monotonic() - last_request)
        if delay > 0:
            time.sleep(delay)
        query = urllib.parse.urlencode({**params, "apikey": key})
        try:
            data = _json_url(f"https://financialmodelingprep.com/stable/{endpoint}?{query}", timeout=timeout)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"FMP transcript {endpoint} HTTP {exc.code}. Check API access and quotas.") from None
        except (urllib.error.URLError, TimeoutError, ValueError):
            raise RuntimeError(f"FMP transcript {endpoint} could not be fetched or decoded") from None
        finally:
            last_request = time.monotonic()
        if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
            raise RuntimeError(f"Unexpected FMP response from {endpoint}. Check transcript entitlement.")
        return data

    rows: list[dict] = []
    for ticker in _clean_tickers(tickers):
        listing = request("earning-call-transcript-dates", symbol=ticker)
        periods = set()
        for entry in listing:
            try:
                yr = int(entry["fiscalYear"] if "fiscalYear" in entry else entry["year"])
                qt = int(entry["quarter"])
            except (KeyError, TypeError, ValueError):
                raise RuntimeError("FMP transcript listing is missing a fiscal year or quarter") from None
            if (year is None or yr == year) and (quarter is None or qt == quarter):
                periods.add((yr, qt))
        for yr, qt in sorted(periods, reverse=True)[:max_per_ticker]:
            data = request("earning-call-transcript", symbol=ticker, year=yr, quarter=qt)
            observed = datetime.now(timezone.utc)
            for transcript in data:
                content = str(transcript.get("content") or "").strip()
                if not content:
                    continue
                if str(transcript.get("symbol", ticker)).upper() != ticker:
                    raise RuntimeError(f"FMP transcript symbol mismatch for {ticker} Q{qt} {yr}")
                event_time = pd.to_datetime(transcript.get("date"), utc=True, errors="coerce")
                if pd.isna(event_time):
                    raise RuntimeError(f"FMP transcript call date missing for {ticker} Q{qt} {yr}")
                rows.append(
                    {
                        "ticker": ticker,
                        "timestamp": event_time,
                        "observed_at": observed,
                        "available_at": observed,
                        "headline": f"{ticker} Q{qt} {yr} Earnings Call Transcript",
                        "summary": content[:600],
                        "body": content,
                        "url": "",
                        "source": "fmp_transcripts",
                        "source_id": f"{ticker}-{yr}-Q{qt}",
                    }
                )
    return records_from_frame(pd.DataFrame(rows), source="fmp_transcripts")


# ---------------------------------------------------------------------------
# CBOE delayed options-chain snapshot (per-ticker, no auth)
# ---------------------------------------------------------------------------

def _cboe_market_snapshot_day(payload: dict) -> pd.Timestamp:
    data = payload.get("data") or {}
    raw = data.get("last_trade_time") or payload.get("timestamp")
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    if pd.isna(ts):
        return pd.Timestamp.utcnow().normalize()
    return ts.normalize()


def _cboe_options_aggregate(payload: dict, *, sigma_threshold: float = 3.0) -> dict:
    """Reduce a CBOE options chain payload into a per-ticker daily summary
    plus a list of unusual-flow strikes (volume > sigma * sqrt(open_interest))."""
    data = payload.get("data") or {}
    options = data.get("options") or []
    current_price = float(data.get("current_price") or 0)
    snapshot_day = _cboe_market_snapshot_day(payload)
    summary: dict = {
        "current_price": current_price,
        "stock_volume": int(data.get("volume") or 0),
        "iv30": float(data.get("iv30") or 0),
        "iv30_change_percent": float(data.get("iv30_change_percent") or 0),
        "snapshot_timestamp": payload.get("timestamp"),
        "market_last_trade_time": data.get("last_trade_time"),
        "snapshot_date": snapshot_day,
    }
    call_vol = put_vol = 0
    call_oi = put_oi = 0
    call_premium = put_premium = 0.0
    unusual_strikes: list[dict] = []
    for opt in options:
        sym = str(opt.get("option") or "")
        # OCC symbol convention: ROOT[date 6 chars]C/P[strike 8 chars]
        if len(sym) < 15:
            continue
        side_char = sym[-9:-8]
        is_call = side_char == "C"
        vol = int(opt.get("volume") or 0)
        oi = int(opt.get("open_interest") or 0)
        last = float(opt.get("last_trade_price") or 0)
        if is_call:
            call_vol += vol
            call_oi += oi
            call_premium += vol * last * 100
        else:
            put_vol += vol
            put_oi += oi
            put_premium += vol * last * 100
        baseline = max(oi, 1) ** 0.5 * sigma_threshold
        if vol > baseline and vol > 50:  # also require minimum absolute volume
            strike = float(opt.get("option") and sym[-8:]) / 1000.0 if sym[-8:].isdigit() else 0.0
            expiry_raw = sym[-15:-9]
            expiry = pd.to_datetime(f"20{expiry_raw}", format="%Y%m%d", errors="coerce") if expiry_raw.isdigit() else pd.NaT
            dte = int((expiry - snapshot_day.tz_localize(None)).days) if pd.notna(expiry) else None
            unusual_strikes.append(
                {
                    "contract": sym,
                    "side": "call" if is_call else "put",
                    "expiry": expiry.date().isoformat() if pd.notna(expiry) else "",
                    "dte": dte,
                    "strike": strike,
                    "volume": vol,
                    "open_interest": oi,
                    "iv": float(opt.get("iv") or 0),
                    "delta": float(opt.get("delta") or 0),
                    "last": last,
                    "premium": vol * last * 100,
                    "ratio": vol / max(oi, 1),
                    "strike_distance_pct": (strike / current_price - 1.0) if current_price > 0 else None,
                }
            )
    summary.update(
        {
            "call_volume": call_vol,
            "put_volume": put_vol,
            "call_open_interest": call_oi,
            "put_open_interest": put_oi,
            "call_premium": call_premium,
            "put_premium": put_premium,
            "put_call_volume_ratio": (put_vol / call_vol) if call_vol > 0 else None,
            "unusual_strike_count": len(unusual_strikes),
            "unusual_total_volume": sum(s["volume"] for s in unusual_strikes),
        }
    )
    # Keep all unusual strikes for the strike-level table; ticker-level
    # catalyst records only serialize the top few for readability.
    unusual_strikes.sort(key=lambda s: -s["ratio"])
    summary["unusual_strikes"] = unusual_strikes
    return summary


def fetch_cboe_options_snapshot(
    tickers: Iterable[str],
    *,
    sigma_threshold: float = 3.0,
    min_interval_s: float = 0.5,
    timeout: int = 45,
    max_retries: int = 3,
    retry_backoff_s: float = 1.5,
    max_consecutive_forbidden: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pull per-ticker delayed options chains from CBOE's free CDN.

    Returns two frames:
    - summary_df: one row per ticker with aggregate flow metrics + iv30 +
      stock volume + put-call ratio + unusual-strike count.
    - records_df: catalyst-shaped records (one per ticker with unusual flow)
      suitable for merging into ``news_records.parquet``.

    HTTP 403 is not retried, and ``max_consecutive_forbidden`` 403s in a row
    raise ``RuntimeError``: since 2026-11-19 the CDN redirects to
    cdn-api.cboe.com, where Cloudflare blocks this client for every ticker.
    Retrying each ticker took ~9.5 s, so the stage hit its 2 h timeout and the
    whole nightly was stamped failed.
    """
    import urllib.error

    summary_rows: list[dict] = []
    strike_rows: list[dict] = []
    record_rows: list[dict] = []
    last_request = 0.0
    consecutive_forbidden = 0
    for ticker in _clean_tickers(tickers):
        elapsed = time.monotonic() - last_request
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{ticker}.json"
        payload = None
        forbidden = False
        for attempt in range(max_retries + 1):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CynolycusBot research)"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read())
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 403:
                    forbidden = True
                    break
                if attempt < max_retries:
                    time.sleep(retry_backoff_s * (attempt + 1))
            except Exception:
                if attempt < max_retries:
                    time.sleep(retry_backoff_s * (attempt + 1))
        last_request = time.monotonic()
        consecutive_forbidden = consecutive_forbidden + 1 if forbidden else 0
        if consecutive_forbidden >= max_consecutive_forbidden:
            raise RuntimeError(
                f"CBOE delayed-quotes CDN returned HTTP 403 for {consecutive_forbidden} "
                f"consecutive tickers (last: {ticker}); the source is blocking this client"
            )
        if not payload or "data" not in payload:
            continue
        try:
            summary = _cboe_options_aggregate(payload, sigma_threshold=sigma_threshold)
        except Exception:
            continue
        summary["ticker"] = ticker
        snapshot_date = summary.get("snapshot_date") or pd.Timestamp.utcnow().normalize()
        summary_rows.append(summary)
        for strike in summary.get("unusual_strikes", []):
            strike_rows.append(
                {
                    "ticker": ticker,
                    "snapshot_date": snapshot_date,
                    "snapshot_timestamp": summary.get("snapshot_timestamp"),
                    "market_last_trade_time": summary.get("market_last_trade_time"),
                    "current_price": summary.get("current_price"),
                    **strike,
                }
            )

        # Emit a catalyst news_record only if there's meaningful unusual flow
        if summary["unusual_strike_count"] >= 3 and summary["unusual_total_volume"] >= 1000:
            cp = summary["call_premium"]
            pp = summary["put_premium"]
            bias = "bullish" if cp > pp * 1.5 else ("bearish" if pp > cp * 1.5 else "mixed")
            headline = (
                f"Unusual options activity ({bias}): "
                f"{summary['unusual_total_volume']:,} contracts across "
                f"{summary['unusual_strike_count']} strikes; call premium ${cp:,.0f} put premium ${pp:,.0f}; "
                f"iv30={summary['iv30']:.1f} ({summary['iv30_change_percent']:+.1f}%)"
            )
            record_rows.append(
                {
                    "ticker": ticker,
                    "timestamp": snapshot_date,
                    "headline": headline,
                    "summary": json.dumps(summary["unusual_strikes"][:10]),
                    "url": f"https://www.cboe.com/delayed_quote/{ticker}/quote_table",
                    "source": "cboe_options_flow",
                    "source_id": f"{ticker}-{pd.Timestamp(snapshot_date).strftime('%Y%m%d')}",
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        # Drop the heavyweight unusual_strikes column from the summary parquet
        # — it's preserved inside the news_record summary field as JSON.
        if "unusual_strikes" in summary_df.columns:
            summary_df = summary_df.drop(columns=["unusual_strikes"])
    records_df = records_from_frame(pd.DataFrame(record_rows), source="cboe_options_flow")
    strike_df = pd.DataFrame(strike_rows)
    return summary_df, records_df, strike_df


# ---------------------------------------------------------------------------
# FINRA daily short-sale volume backfill
# ---------------------------------------------------------------------------


def fetch_finra_short_volume_day(
    date: str | pd.Timestamp,
    *,
    timeout: int = 20,
) -> pd.DataFrame:
    """Pull one trading-day's Consolidated NMS short-sale volume CSV.

    Returns long-format frame with columns:
    date, ticker, short_volume, short_exempt_volume, total_volume, market.
    """
    ts = pd.Timestamp(date)
    url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ts.strftime('%Y%m%d')}.txt"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CynolycusBot research)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return pd.DataFrame(columns=["date", "ticker", "short_volume", "short_exempt_volume", "total_volume", "market"])
    rows: list[dict] = []
    for line in text.splitlines()[1:]:  # skip header
        parts = line.split("|")
        if len(parts) < 5 or parts[0] == "" or parts[1] in {"", "Symbol"}:
            continue
        try:
            rows.append(
                {
                    "date": pd.to_datetime(parts[0], format="%Y%m%d"),
                    "ticker": parts[1].upper(),
                    "short_volume": float(parts[2] or 0),
                    "short_exempt_volume": float(parts[3] or 0),
                    "total_volume": float(parts[4] or 0),
                    "market": parts[5] if len(parts) > 5 else "",
                }
            )
        except (ValueError, IndexError):
            continue
    return pd.DataFrame(rows)


def fill_missing_finra_daily_files(
    daily_dir: object,
    *,
    end: str | pd.Timestamp,
    lookback_sessions: int = 10,
    fetch: Callable[[pd.Timestamp], pd.DataFrame] = fetch_finra_short_volume_day,
) -> dict[str, list[str]]:
    """Fetch every trading day in the trailing window that has no daily file.

    The nightly stage used to fetch a single day, so a run that was missed,
    died early, or hit a network error (``fetch_finra_short_volume_day`` returns
    an empty frame for any failure, indistinguishable from a holiday) left a
    hole no later run revisited: seven sessions between 2026-08-18 and
    2026-10-08. Walking the last ``lookback_sessions`` trading days ending at
    ``end`` makes the stage self-healing. Existing files are never refetched or
    rewritten, and non-trading days are skipped without a request.

    Returns ``{"written": [...], "empty": [...]}`` as YYYYMMDD keys, oldest
    first. An ``empty`` day got no rows back and is retried on the next run.
    """
    from datetime import timedelta
    from pathlib import Path

    from core.calendar import is_trading_day

    if lookback_sessions < 1:
        raise ValueError("lookback_sessions must be >= 1")
    daily_dir = Path(daily_dir)
    daily_dir.mkdir(parents=True, exist_ok=True)

    sessions = []
    day = pd.Timestamp(end).date()
    while len(sessions) < lookback_sessions:
        if is_trading_day(day):
            sessions.append(day)
        day -= timedelta(days=1)

    written: list[str] = []
    empty: list[str] = []
    for session in reversed(sessions):
        key = session.strftime("%Y%m%d")
        out_path = daily_dir / f"{key}.parquet"
        if out_path.exists():
            continue
        df = fetch(pd.Timestamp(session))
        if df.empty:
            empty.append(key)
            continue
        got = set(pd.to_datetime(df["date"]).dt.strftime("%Y%m%d"))
        if got != {key}:
            raise ValueError(f"FINRA file requested for {key} carries dates {sorted(got)}")
        tmp_path = out_path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, out_path)
        written.append(key)
    return {"written": written, "empty": empty}


def backfill_finra_short_volume(
    *,
    start: str,
    end: str,
    output_path: object,
    min_interval_s: float = 0.3,
    progress_every: int = 50,
) -> pd.DataFrame:
    """Backfill the consolidated NMS short-sale volume CSV for every
    trading day in [start, end] into a single long parquet.

    Skips weekends and silently skips any day where FINRA returns 404
    (market holidays).
    """
    from pathlib import Path
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    days = pd.date_range(start_ts, end_ts, freq="B")  # business days
    frames: list[pd.DataFrame] = []
    last_request = 0.0
    for i, d in enumerate(days):
        elapsed = time.monotonic() - last_request
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        df = fetch_finra_short_volume_day(d)
        last_request = time.monotonic()
        if not df.empty:
            frames.append(df)
        if (i + 1) % progress_every == 0:
            print(f"  finra backfill: {i + 1}/{len(days)} days, rows so far: {sum(len(f) for f in frames):,}", flush=True)
    if not frames:
        out = pd.DataFrame()
        out.to_parquet(output_path, index=False)
        return out
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(output_path, index=False)
    return out


def emit_finra_short_spike_records(
    short_volume_path: object,
    *,
    z_threshold: float = 2.0,
    window: int = 20,
    min_total_volume: float = 100000.0,
) -> pd.DataFrame:
    """Generate news_record-shaped catalyst events from a FINRA short-volume
    backfill parquet. Emits one record per (ticker, date) where the
    z-score of short_ratio (per ticker, rolling-mean centered) exceeds
    ``z_threshold`` in either direction.
    """
    from pathlib import Path
    df = pd.read_parquet(short_volume_path) if Path(short_volume_path).exists() else pd.DataFrame()
    if df.empty:
        return records_from_frame(pd.DataFrame(), source="finra_short_spike")
    df = df[df["total_volume"] >= float(min_total_volume)].copy()
    df["short_ratio"] = df["short_volume"] / df["total_volume"].clip(lower=1)
    df = df.sort_values(["ticker", "date"])
    grp = df.groupby("ticker")
    df["mean_ratio"] = grp["short_ratio"].transform(lambda s: s.rolling(window, min_periods=5).mean())
    df["std_ratio"] = grp["short_ratio"].transform(lambda s: s.rolling(window, min_periods=5).std())
    df["zscore"] = (df["short_ratio"] - df["mean_ratio"]) / df["std_ratio"].replace(0, pd.NA)
    spikes = df[df["zscore"].abs() >= float(z_threshold)].copy()
    if spikes.empty:
        return records_from_frame(pd.DataFrame(), source="finra_short_spike")
    rows: list[dict] = []
    for _, r in spikes.iterrows():
        direction = "elevated" if r["zscore"] > 0 else "depressed"
        headline = (
            f"Short-volume {direction} (z={r['zscore']:+.1f}σ): "
            f"{int(r['short_volume']):,} shorted of {int(r['total_volume']):,} "
            f"({r['short_ratio'] * 100:.1f}% vs {r['mean_ratio'] * 100:.1f}% baseline)"
        )
        ts = pd.Timestamp(r["date"]).tz_localize("UTC")
        rows.append(
            {
                "ticker": r["ticker"],
                "timestamp": ts,
                "headline": headline,
                "summary": f"short_ratio={r['short_ratio']:.4f} mean={r['mean_ratio']:.4f} std={r['std_ratio']:.4f} z={r['zscore']:.2f}",
                "url": "https://www.finra.org/finra-data/browse-catalog/short-sale-volume-data/daily-short-sale-volume-files",
                "source": "finra_short_spike",
                "source_id": f"{r['ticker']}-{ts.strftime('%Y%m%d')}",
            }
        )
    return records_from_frame(pd.DataFrame(rows), source="finra_short_spike")


# ---------------------------------------------------------------------------
# yfinance company profile backfill (replaces FMP profile)
# ---------------------------------------------------------------------------

YFINANCE_PROFILE_FIELDS: tuple[str, ...] = (
    "symbol",
    "shortName",
    "longName",
    "sector",
    "sectorDisp",
    "industry",
    "industryDisp",
    "country",
    "marketCap",
    "enterpriseValue",
    "sharesOutstanding",
    "floatShares",
    "exchange",
    "quoteType",
    "fullTimeEmployees",
    "longBusinessSummary",
    "website",
    "beta",
    "averageVolume",
    "averageVolume10days",
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "profitMargins",
    "operatingMargins",
    "totalRevenue",
    "grossProfits",
    "earningsGrowth",
    "revenueGrowth",
    "dividendYield",
    "shortRatio",
    "heldPercentInstitutions",
    "heldPercentInsiders",
)


def fetch_yfinance_profiles(
    tickers: Iterable[str],
    *,
    min_interval_s: float = 0.4,
    progress_every: int = 100,
) -> pd.DataFrame:
    """Pull yf.Ticker(t).info for each ticker and reduce to a fixed schema.

    Free, unlimited. ~0.5s per ticker — full 1077 takes ~9 minutes.
    """
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame()

    cleaned = _clean_tickers(tickers)
    rows: list[dict] = []
    last_request = 0.0
    for i, ticker in enumerate(cleaned):
        elapsed = time.monotonic() - last_request
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        info: dict = {}
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}
        last_request = time.monotonic()
        if not info:
            continue
        row: dict = {"ticker": ticker, "snapshot_date": pd.Timestamp.utcnow().normalize()}
        for f in YFINANCE_PROFILE_FIELDS:
            val = info.get(f)
            if isinstance(val, (list, dict)):
                val = json.dumps(val)[:1000]
            # yfinance occasionally returns the string "Infinity" or "-Infinity"
            # in numeric fields (e.g. trailingPE when earnings are negative).
            # pyarrow can't mix str + float in one column, so coerce here.
            if isinstance(val, str) and val.strip().lower() in {"infinity", "-infinity", "nan"}:
                val = None
            row[f] = val
        rows.append(row)
        if (i + 1) % progress_every == 0:
            print(f"  yfinance profile: {i + 1}/{len(cleaned)} tickers ({len(rows)} successful)", flush=True)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Earnings Calendar / Economic Calendar / NASDAQ Short Interest /
# USAspending Government Contracts
# ─────────────────────────────────────────────────────────────────────────────

def fetch_earnings_calendar(
    tickers: Iterable[str],
    *,
    min_interval_s: float = 0.4,
    request_timeout_s: float = 20.0,
    progress_every: int = 100,
    _fetch_one: Callable[[str], object] | None = None,
) -> pd.DataFrame:
    """Pull upcoming earnings dates from yfinance.

    Schema: ticker | next_earnings_date | days_to_earnings | is_earnings_week | snapshot_date
    is_earnings_week=True when the date falls within [-3, +7] calendar days of today.

    Yahoo requests run in a disposable worker process.  ``yfinance`` normally
    supplies an HTTP timeout, but a curl request can still wedge below Python's
    timeout handling.  The parent therefore enforces a hard per-ticker deadline
    and replaces the worker after a timeout, so one symbol can never pin the
    full-universe sweep indefinitely.
    """
    _empty = pd.DataFrame(columns=["ticker", "next_earnings_date", "days_to_earnings", "is_earnings_week", "snapshot_date"])
    today = pd.Timestamp.now().normalize()
    rows: list[dict] = []
    last_req = 0.0

    import multiprocessing as mp

    cleaned = _clean_tickers(tickers)
    if not cleaned:
        return _empty
    timeout_count = 0
    worker = _fetch_one or _fetch_one_earnings_calendar
    # Spawn avoids inheriting pandas/curl/BLAS thread state into the network
    # worker. The modest startup cost is paid only once per 250 tickers.
    ctx = mp.get_context("spawn")
    request_q, response_q, worker_proc = _start_earnings_worker(ctx, worker)
    try:
        for i, ticker in enumerate(cleaned, 1):
            elapsed = time.monotonic() - last_req
            if elapsed < min_interval_s:
                time.sleep(min_interval_s - elapsed)
            request_q.put(ticker)
            try:
                earn_raw = response_q.get(timeout=max(1.0, float(request_timeout_s)))
            except queue.Empty:
                timeout_count += 1
                print(
                    f"  earnings calendar: {ticker} timed out after {request_timeout_s:g}s; "
                    "restarting worker",
                    flush=True,
                )
                _stop_earnings_worker(worker_proc, request_q, response_q)
                request_q, response_q, worker_proc = _start_earnings_worker(ctx, worker)
                earn_raw = None
            last_req = time.monotonic()

            if earn_raw is not None:
                try:
                    next_date = pd.Timestamp(earn_raw).normalize()
                except Exception:
                    next_date = None
                if next_date is not None:
                    days = int((next_date - today).days)
                    rows.append({
                        "ticker": ticker,
                        "next_earnings_date": next_date,
                        "days_to_earnings": days,
                        "is_earnings_week": -3 <= days <= 7,
                        "snapshot_date": today,
                    })
            if progress_every and i % int(progress_every) == 0:
                print(
                    f"  earnings calendar: {i}/{len(cleaned)} tickers, "
                    f"{len(rows)} dates, {timeout_count} timeouts",
                    flush=True,
                )
            if i % 250 == 0 and i < len(cleaned):
                _stop_earnings_worker(worker_proc, request_q, response_q, graceful=True)
                request_q, response_q, worker_proc = _start_earnings_worker(ctx, worker)
    finally:
        _stop_earnings_worker(worker_proc, request_q, response_q, graceful=True)

    return pd.DataFrame(rows) if rows else _empty


def _fetch_one_earnings_calendar(ticker: str):
    """Return one raw earnings date; isolated by the parent for hard timeout."""
    try:
        import yfinance as yf

        cal = yf.Ticker(ticker).calendar or {}
    except Exception:
        return None
    earn_raw = cal.get("Earnings Date") or cal.get("earningsDate")
    if isinstance(earn_raw, (list, tuple)):
        earn_raw = earn_raw[0] if earn_raw else None
    # After a report, `calendar` keeps the passed date for weeks (2026-11-23: 64% of the
    # universe), while `get_earnings_dates` already lists the next one (NVDA: calendar
    # 2026-11-17, earnings dates 2027-02-24). Ask it only for those names.
    today = pd.Timestamp.now().normalize()
    try:
        stale = earn_raw is None or pd.Timestamp(earn_raw).normalize() < today
    except Exception:
        stale = True
    if stale:
        try:
            ed = yf.Ticker(ticker).get_earnings_dates(limit=4)
            if ed is not None and not ed.empty:
                idx = pd.DatetimeIndex(ed.index)
                idx = idx.tz_localize(None) if idx.tz is None else idx.tz_convert("America/New_York").tz_localize(None)
                future = idx[idx.normalize() >= today]
                if len(future):
                    earn_raw = future.min().normalize()
        except Exception:
            pass
    return earn_raw


def _earnings_worker_loop(request_q, response_q, fetch_one: Callable[[str], object]) -> None:
    while True:
        ticker = request_q.get()
        if ticker is None:
            return
        response_q.put(fetch_one(str(ticker)))


def _start_earnings_worker(ctx, fetch_one: Callable[[str], object]):
    request_q = ctx.Queue(maxsize=1)
    response_q = ctx.Queue(maxsize=1)
    proc = ctx.Process(
        target=_earnings_worker_loop,
        args=(request_q, response_q, fetch_one),
        daemon=True,
    )
    proc.start()
    return request_q, response_q, proc


def _stop_earnings_worker(proc, request_q, response_q, *, graceful: bool = False) -> None:
    if graceful and proc.is_alive():
        try:
            request_q.put_nowait(None)
        except queue.Full:
            pass
        proc.join(timeout=2)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2)
    if proc.is_alive() and hasattr(proc, "kill"):
        proc.kill()
        proc.join(timeout=2)
    for work_q in (request_q, response_q):
        try:
            work_q.close()
            work_q.join_thread()
        except Exception:
            pass


# ── Economic calendar (TradingView public endpoint) ───────────────────────────

_TV_ECON_URL = "https://economic-calendar.tradingview.com/events"
_TV_ECON_HEADERS = {
    "Accept": "application/json",
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
}


def _safe_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).replace("%", "").replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def fetch_economic_calendar(
    *,
    start: str | None = None,
    end: str | None = None,
    countries: str = "US",
    timeout: int = 20,
) -> pd.DataFrame:
    """Fetch macro events (CPI, NFP, FOMC) from TradingView's public economic calendar.

    No API key required. Returns actual/forecast/previous where available.
    Schema: event | event_date | actual | forecast | previous | surprise | importance | country
    """
    _empty = pd.DataFrame(columns=["event", "event_date", "actual", "forecast", "previous", "surprise", "importance", "country"])
    today = pd.Timestamp.now().normalize()
    _start = pd.Timestamp(start) if start else today - pd.Timedelta(days=30)
    _end = pd.Timestamp(end) if end else today + pd.Timedelta(days=30)

    params = urllib.parse.urlencode({
        "from": _start.strftime("%Y-%m-%dT00:00:00.000Z"),
        "to": _end.strftime("%Y-%m-%dT23:59:59.000Z"),
        "countries": countries,
    })
    url = f"{_TV_ECON_URL}?{params}"

    try:
        req = urllib.request.Request(url, headers=_TV_ECON_HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("fetch_economic_calendar failed: %s", exc)
        return _empty

    events = raw if isinstance(raw, list) else raw.get("result", raw.get("data", raw.get("events", [])))
    if not events:
        return _empty

    rows = []
    for ev in events:
        try:
            actual = _safe_float(ev.get("actual") or ev.get("actual_value"))
            forecast = _safe_float(ev.get("forecast") or ev.get("consensus"))
            previous = _safe_float(ev.get("previous") or ev.get("prev"))
            surprise = (actual - forecast) if (actual is not None and forecast is not None) else None
            rows.append({
                "event": str(ev.get("title") or ev.get("event") or ev.get("name") or ""),
                "event_date": str(ev.get("date") or ev.get("datetime") or ev.get("time") or ""),
                "actual": actual,
                "forecast": forecast,
                "previous": previous,
                "surprise": surprise,
                "importance": str(ev.get("importance") or ev.get("impact") or ""),
                "country": str(ev.get("country") or countries),
            })
        except Exception:
            continue

    if not rows:
        return _empty
    df = pd.DataFrame(rows)
    df["event_date"] = pd.to_datetime(df["event_date"], utc=True, errors="coerce")
    return df


# ── NASDAQ/NYSE bi-monthly short interest (via yfinance) ─────────────────────
#
# The old nasdaqtrader.com CDN URLs are defunct and the FINRA API requires
# OAuth for data after 2018. yfinance surfaces the same FINRA-reported
# sharesShort / shortRatio fields, updated bi-monthly, from its info endpoint.


def fetch_nasdaq_short_interest(
    tickers: "Iterable[str] | None" = None,
    *,
    min_interval_s: float = 0.4,
) -> pd.DataFrame:
    """Fetch bi-monthly short interest per ticker via yfinance (FINRA-sourced).

    Returns total shares short, days-to-cover, and short % of float — the same
    figures NASDAQ/NYSE publish bi-monthly, proxied through yfinance.info.

    Schema: ticker | settlement_date | short_interest | avg_daily_vol |
            days_to_cover | short_pct_float | source
    """
    _empty = pd.DataFrame(columns=[
        "ticker", "settlement_date", "short_interest",
        "avg_daily_vol", "days_to_cover", "short_pct_float", "source",
    ])
    try:
        import yfinance as yf
    except ImportError:
        return _empty

    if tickers is None:
        return _empty

    today = pd.Timestamp.now().normalize()
    rows: list[dict] = []
    last_req = 0.0

    for ticker in _clean_tickers(tickers):
        elapsed = time.monotonic() - last_req
        if elapsed < min_interval_s:
            time.sleep(min_interval_s - elapsed)
        try:
            info = yf.Ticker(ticker).info or {}
        except Exception:
            info = {}
        last_req = time.monotonic()

        shares_short = info.get("sharesShort")
        if shares_short is None:
            continue
        rows.append({
            "ticker": ticker,
            "settlement_date": today,
            "short_interest": int(shares_short),
            "avg_daily_vol": info.get("averageVolume"),
            "days_to_cover": info.get("shortRatio"),
            "short_pct_float": info.get("shortPercentOfFloat"),
            "source": "yfinance_short_interest",
        })

    return pd.DataFrame(rows) if rows else _empty


# ── USAspending.gov government contracts ──────────────────────────────────────

# Known-contractor name fragments → ticker (case-insensitive substring match)
_USASPENDING_HINTS: dict[str, str] = {
    "lockheed martin": "LMT",
    "raytheon": "RTX",
    "rtx corporation": "RTX",
    "boeing": "BA",
    "northrop grumman": "NOC",
    "general dynamics": "GD",
    "l3harris": "LHX",
    "l3 harris": "LHX",
    "leidos": "LDOS",
    "science applications international": "SAIC",
    "saic-frederick": "SAIC",
    "booz allen": "BAH",
    "caci international": "CACI",
    "parsons corporation": "PSN",
    "parsons government": "PSN",
    "palantir": "PLTR",
    "ibm corporation": "IBM",
    "microsoft corporation": "MSFT",
    "amazon web services": "AMZN",
    "amazon.com services": "AMZN",
    "alphabet": "GOOGL",
    "google llc": "GOOGL",
    "verizon": "VZ",
    "at&t": "T",
    "dell technologies": "DELL",
    "hewlett packard enterprise": "HPE",
    "hp inc": "HPQ",
    "accenture federal": "ACN",
    "general electric": "GE",
    "textron": "TXT",
    "huntington ingalls": "HII",
    "transdigm": "TDG",
    "heico": "HEI",
    "kratos defense": "KTOS",
    "aerojet rocketdyne": "AJRD",
    "bae systems": "BAESY",
    "leonardo drs": "DRS",
}

_USASPENDING_URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
# Windows corporate proxy chains often present self-signed certs; create an
# unverified SSL context used only for the government API endpoint.
import ssl as _ssl
_USASPENDING_SSL_CTX = _ssl.create_default_context()
_USASPENDING_SSL_CTX.check_hostname = False
_USASPENDING_SSL_CTX.verify_mode = _ssl.CERT_NONE


def _recipient_to_ticker(name: str, universe: list[str] | None) -> str | None:
    name_lo = name.lower()
    for frag, ticker in _USASPENDING_HINTS.items():
        if frag in name_lo:
            if universe is None or ticker in universe:
                return ticker
    if universe:
        clean = "".join(c for c in name_lo if c.isalnum())
        for t in universe:
            if t.lower() in name_lo or clean.startswith(t.lower()):
                return t
    return None


def fetch_usaspending_contracts(
    tickers: "Iterable[str] | None" = None,
    *,
    start: "str | None" = None,
    end: "str | None" = None,
    min_award_amount: float = 10_000_000,
    limit_per_page: int = 100,
    max_pages: int = 5,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch US government contract awards ≥ $10M from USAspending.gov (no API key).

    Matches recipient names to tickers via a known-contractor hints map plus
    direct ticker substring matching if a universe list is supplied.

    Schema: ticker | award_id | recipient_name | award_amount | award_date |
            description | agency | snapshot_date
    """
    _empty = pd.DataFrame(columns=[
        "ticker", "award_id", "recipient_name", "award_amount",
        "award_date", "description", "agency", "snapshot_date",
    ])
    today = pd.Timestamp.now().normalize()
    _start = (pd.Timestamp(start) if start else today - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    _end = (pd.Timestamp(end) if end else today).strftime("%Y-%m-%d")
    universe = _clean_tickers(tickers) if tickers else None

    rows: list[dict] = []
    for page in range(1, max_pages + 1):
        body = json.dumps({
            "filters": {
                "award_type_codes": ["A", "B", "C", "D"],
                "time_period": [{"start_date": _start, "end_date": _end}],
                "award_amounts": [{"lower_bound": min_award_amount}],
            },
            "fields": ["Award ID", "Recipient Name", "Award Amount", "Start Date", "Description", "Awarding Agency Name"],
            "sort": "Award Amount",
            "order": "desc",
            "limit": limit_per_page,
            "page": page,
        }).encode("utf-8")

        try:
            req = urllib.request.Request(
                _USASPENDING_URL,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "CynolycusBot-research/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout, context=_USASPENDING_SSL_CTX) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("fetch_usaspending_contracts page=%d failed: %s", page, exc)
            break

        results = payload.get("results", [])
        if not results:
            break

        for rec in results:
            recipient = str(rec.get("Recipient Name") or "")
            matched = _recipient_to_ticker(recipient, universe)
            if universe and matched is None:
                continue
            try:
                award_date = pd.Timestamp(str(rec.get("Start Date") or ""))
            except Exception:
                award_date = pd.NaT
            rows.append({
                "ticker": matched or "",
                "award_id": str(rec.get("Award ID") or ""),
                "recipient_name": recipient,
                "award_amount": float(rec.get("Award Amount") or 0),
                "award_date": award_date,
                "description": str(rec.get("Description") or "")[:500],
                "agency": str(rec.get("Awarding Agency Name") or ""),
                "snapshot_date": today,
            })

        has_next = payload.get("page_metadata", {}).get("hasNext", len(results) == limit_per_page)
        if not has_next:
            break

    return pd.DataFrame(rows) if rows else _empty
