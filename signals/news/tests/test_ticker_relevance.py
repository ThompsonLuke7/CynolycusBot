"""Ticker attribution must survive tickers that collide with finance vocabulary.

Every headline below is a REAL row from
signals/news/data/processed/live_catalyst_records.parquet as of 2026-08-03.
`fetch_google_news_rss` queries `"{ticker}" stock` and stamps the result with
that ticker without ever checking the article is about that company.
"""
from __future__ import annotations

import pandas as pd
import pytest

from signals.news.ticker_relevance import classify, filter_frame, is_relevant


# --- the reported case: RSI (Rush Street Interactive) vs the RSI indicator ----

@pytest.mark.parametrize("headline,reason_prefix", [
    ("How to Read and Analyze Stocks: P/E Ratio, RSI, Volume, and More - Binance",
     "ambiguous_ticker_in_indicator_context"),
    ("PayPal Shares Pause as Turnaround Momentum Collides With Overbought RSI - Benzinga",
     "ambiguous_ticker_in_indicator_context"),
    ("These consumer staples stocks show weak RSI ahead of Q2 results (XLP:NYSEARCA) - Seeking Alpha",
     "foreign_symbol_qualified"),
    ("Overbought industrials stocks to watch this Q2 earnings season (XLI:NYSEARCA) - Seeking Alpha",
     "foreign_symbol_qualified"),
    ("Trend Tracker for (RSI.DB.F) (RSI.DB.F:CA) - Stock Traders Daily",
     "foreign_symbol_qualified"),
    ("DBS Stock Gains 2.45% Today, RSI: Full Details - JournalArta",
     "ambiguous_ticker_with_other_symbol"),
])
def test_rsi_indicator_articles_are_rejected(headline, reason_prefix):
    ok, why = classify("RSI", headline)
    assert ok is False
    assert why.startswith(reason_prefix)


@pytest.mark.parametrize("headline", [
    "Rush Street Interactive (RSI) Stock Could Be 3.6% Undervalued After Strong Earnings Beat - simplywall.st",
    "JPMorgan Chase & Co. Issues Positive Forecast for Rush Street Interactive (NYSE:RSI) Stock Price - MarketBeat",
    "Is Rush Street Interactive's Dual Russell 2000 Additions Reframing The Investment Case For RSI? - simplywall.st",
    # No symbol markup at all, but nothing says it is about anything else.
    "RSI Maintained by Wells Fargo -- Price Target Raised to $35.00 - GuruFocus",
    "RSI Maintained by Susquehanna -- Price Target Raised to $36.00 - GuruFocus",
])
def test_genuine_rush_street_articles_are_kept(headline):
    assert is_relevant("RSI", headline) is True


# --- the same defect on other tickers, found while validating the fix --------

@pytest.mark.parametrize("ticker,headline", [
    # "Shares Gap Up/Down" — the word, not Gap Inc.
    ("GAP", "Visteon (NASDAQ:VC) Shares Gap Up on Analyst Upgrade - MarketBeat"),
    ("GAP", "Bloom Energy (NYSE:BE) Shares Gap Down - Should You Sell? - MarketBeat"),
    # "files Form 144" — the word, not FormFactor.
    ("FORM", "Halliburton (NYSE: HAL) files Form 144 noting 24,778 shares and $889K value - Stock Titan"),
    # The job title, not Cooper Companies.
    ("COO", "Meta Platforms (NASDAQ:META) COO Sells $540,576.45 in Stock - MarketBeat"),
    ("COO", "BOX (NYSE:BOX) COO Olivia Nottebohm Sells 5,834 Shares of Stock - MarketBeat"),
    # Canadian ".U" share classes, not Unity.
    ("U", "(QBTC.U) Equity Market Report (QBTC.U:CA) - Stock Traders Daily"),
    # A different company's note, not Wolverine Worldwide.
    ("WWW", "Old Second Bancorp (NASDAQ: OSBC) clears $61.2M stock repurchase plan - Stock Titan"),
])
def test_other_query_artefacts_are_rejected(ticker, headline):
    assert is_relevant(ticker, headline) is False


def test_real_gap_inc_articles_survive():
    assert is_relevant("GAP", "Gap (GAP): Buy, Sell, or Hold Post Q1 Earnings?") is True
    assert is_relevant("GAP", "Gap (GAP) Stock Fair Value Moves Lower As Old Navy Concerns Reset Analyst Views") is True


# --- the filter must not disturb ordinary records ----------------------------

@pytest.mark.parametrize("ticker,headline", [
    ("NVDA", "NVIDIA (NASDAQ:NVDA) Price Target Raised to $250.00 - MarketBeat"),
    ("AAPL", "Apple unveils new MacBook Pro lineup with M5 chip"),
    ("TSLA", "Tesla Q3 deliveries beat expectations at 512,000 vehicles"),
    ("MU", "Micron Technology Announces Pricing of Senior Notes Offering"),
    # Self-qualified alongside another symbol: still ours.
    ("AMD", "AMD (NASDAQ:AMD) and Intel (NASDAQ:INTC) both rally on chip demand"),
])
def test_ordinary_records_are_untouched(ticker, headline):
    assert is_relevant(ticker, headline) is True


def test_an_exchange_name_alone_is_not_a_foreign_symbol():
    """(NASDAQ: ADAM) must read ADAM as the symbol, never NASDAQ as one."""
    ok, _ = classify("ADAM", "ADAMAS TRUST (NASDAQ: ADAM) director awarded 14,238 deferred stock units")
    assert ok is True


def test_empty_inputs_are_kept():
    assert is_relevant("", "some headline") is True
    assert is_relevant("RSI", "") is True
    assert is_relevant("RSI", None) is True


# --- strict mode is opt-in ----------------------------------------------------

def test_strict_mode_rejects_bare_parenthetical_peers_but_default_does_not():
    tfc = "Truist Cuts Boston Scientific (BSX)'s Target as Doctors Change How They Use Its Heart Device"
    assert is_relevant("TFC", tfc) is True                              # default keeps
    assert is_relevant("TFC", tfc, strict_foreign_symbols=True) is False  # strict drops


def test_strict_mode_still_keeps_a_self_qualified_headline():
    h = "Apple (AAPL) gains as Broadcom (AVGO) rallies"
    assert is_relevant("AAPL", h, strict_foreign_symbols=True) is True


# --- frame API ----------------------------------------------------------------

def test_filter_frame_splits_and_annotates():
    df = pd.DataFrame({
        "ticker": ["RSI", "RSI", "NVDA"],
        "headline": [
            "Rush Street Interactive (RSI) Stock Could Be 3.6% Undervalued",
            "PayPal Shares Pause as Turnaround Momentum Collides With Overbought RSI",
            "NVIDIA beats on earnings",
        ],
    })
    kept, dropped = filter_frame(df)
    assert len(kept) == 2 and len(dropped) == 1
    assert dropped.iloc[0]["ticker_relevance_reason"] == "ambiguous_ticker_in_indicator_context"


def test_filter_frame_tolerates_missing_columns_and_empty_frames():
    empty = pd.DataFrame({"ticker": [], "headline": []})
    kept, dropped = filter_frame(empty)
    assert len(kept) == 0 and len(dropped) == 0
    odd = pd.DataFrame({"symbol": ["RSI"]})
    kept, _ = filter_frame(odd)
    assert len(kept) == 1


# --- name rules C/D/E (2026-12-10): real headlines from the live ledger and Alpaca --

_NAMES = {
    "APP": "AppLovin Corporation", "YOU": "Clear Secure, Inc.", "ON": "ON Semiconductor Corporation",
    "DOW": "Dow Inc.", "GAP": "The Gap, Inc.", "NEXT": "NextDecade Corporation", "META": "Meta Platforms, Inc.",
    "SOFI": "SoFi Technologies, Inc.", "EFX": "Equifax Inc.", "AM": "Antero Midstream Corporation",
    "TFC": "Truist Financial Corporation", "CRL": "Charles River Laboratories International, Inc.",
    "IBM": "International Business Machines Corporation", "LULU": "lululemon athletica inc.",
    "CM": "Canadian Imperial Bank of Commerce", "OTEX": "Open Text Corporation", "MDLZ": "Mondelez International, Inc.",
    "GIL": "Gildan Activewear Inc.", "TYL": "Tyler Technologies, Inc.", "JEF": "Jefferies Financial Group Inc.",
    "NKE": "NIKE, Inc.", "LOW": "Lowe's Companies, Inc.",
}


@pytest.fixture
def names(monkeypatch):
    import signals.news.ticker_relevance as tr

    monkeypatch.setattr(tr, "company_names", lambda: _NAMES)
    tr._name_keys.cache_clear()
    yield
    tr._name_keys.cache_clear()


@pytest.mark.parametrize("ticker,headline,reason", [
    ("APP", "Visa Launches New Payments App for Merchants", "ticker_word_without_company_name"),  # 12-08 APP miss
    ("YOU", "Tutor Perini (TPC) Stock Is Up, What You Need To Know - TradingView", "ticker_word_without_company_name"),
    ("YOU", "Why SIRI Stock Hands You So Much Cash Right Now - Trefis", "ticker_word_without_company_name"),
    ("ON", "Stocks to watch on Monday", "ticker_as_common_word"),
    ("ON", "On Holding Reports Record Quarter", "ticker_word_without_company_name"),
    ("NEXT", "SpaceX stock goes BOOM! What next for Elon Musk's meme stock?", "ticker_as_common_word"),
    ("DOW", "Dow Jones rises 659 points on Coca-Cola, Sherwin-Williams earnings - qz.com", "ticker_word_in_market_context"),
    ("GAP", "Friday's session: gap up and gap down stock in the S&P500 index - ChartMill", "ticker_word_in_market_context"),
    ("META", "the meta trend in markets", "ticker_as_common_word"),
    ("TFC", "Truist Adjusts Price Target on Inspire Medical Systems", "broker_is_subject"),
    ("JEF", "Jefferies Initiates Remix Therapeutics at Buy", "broker_is_subject"),
])
def test_name_rules_reject_misattributed_headlines(names, ticker, headline, reason):
    assert classify(ticker, headline) == (False, reason)


@pytest.mark.parametrize("ticker,headline", [
    ("APP", "AppLovin Shares Fall After Short Report"),
    ("ON", "ON Semiconductor beats estimates"),
    ("DOW", "Dow Inc. cuts dividend"),
    ("GAP", "Gap Raises Full-Year Outlook"),
    ("NEXT", "NextDecade Signs LNG Deal"),
    ("META", "Meta to cut metaverse budget"),
    ("SOFI", "Sofi Stock Is Trending: A Key Level Just Came Into Play - Benzinga"),
    ("TFC", "Truist Raises Dividend on Common Stock"),
    ("NKE", "JPMorgan Adjusts Price Target on Nike to $35"),
    ("GIL", "Gildan Activewear cuts FY26 outlook on a 'rapid change in conditions' (GIL:NYSE) - Seeking Alpha"),
    ("TYL", "TYL Initiates Coverage On Guggenheim -- Rating Set to Buy - GuruFocus"),
])
def test_name_rules_keep_real_company_headlines(names, ticker, headline):
    assert classify(ticker, headline) == (True, "ok")


@pytest.mark.parametrize("ticker,headline,keep", [
    ("EFX", "Enerflex Ltd. Announces Approval of Normal Course Issuer Bid", False),      # TSX:EFX
    ("AM", "Dassault Aviation Presents Falcon 6X and Updates Falcon 10X Program at MEBAA Show", False),
    ("CRL", "Wells Fargo Initiates Coverage on Charles River Laboratories with Overweight Rating", True),
    ("IBM", "IBM Raises Dividend", True),                                                # the symbol itself
    ("LULU", "Lululemon Reports Q3 Results, Cuts Annual Guidance", True),               # lowercase legal name
    ("CM", "CIBC Outlines Strategic Growth Targets at 2026 Investor Day", True),        # initials
    ("OTEX", "OpenText Announces Dividend Increase and Ex-Dividend Date", True),        # joined words
    ("MDLZ", "Mondelēz International Expands Partnership with Circulate Capital", True),  # accent
    ("LOW", "Lowe’s Hosts 2026 Analyst and Investor Conference", True),           # curly apostrophe
])
def test_tagged_sources_need_the_company_name(names, ticker, headline, keep):
    ok, why = classify(ticker, headline, require_company_name=True)
    assert ok is keep, why
    if not keep:
        assert why == "company_name_absent"


def test_a_ticker_with_no_name_on_file_is_kept_by_rule_e(names):
    assert classify("ZZZZ", "Some Unrelated Company Announces Results", require_company_name=True) == (True, "ok")


def test_filter_frame_applies_rule_e_only_to_tagged_sources(names):
    df = pd.DataFrame({
        "ticker": ["EFX", "EFX"],
        "headline": ["Enerflex Ltd. Announces Approval of Normal Course Issuer Bid"] * 2,
        "source": ["alpaca_news", "google_news_rss"],
    })
    kept, dropped = filter_frame(df)
    assert kept["source"].tolist() == ["google_news_rss"]
    assert dropped["ticker_relevance_reason"].tolist() == ["company_name_absent"]
