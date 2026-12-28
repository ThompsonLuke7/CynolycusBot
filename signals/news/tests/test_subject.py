from __future__ import annotations

import pandas as pd
import pytest

from signals.news.subject import issuer_rows, screen_collection, subject_reason


@pytest.mark.parametrize("ticker,headline,source,reason", [
    ("NVDA", "Micron shares jump after Nvidia reports results", "finnhub", "secondary_mention"),
    ("NVDA", "Micron wins contract - Nvidia", "google_news_rss", "no_subject_evidence"),
    ("NVDA", "Markets broadly recover - NVIDIA (NASDAQ:NVDA) - Benzinga", "google_news_rss", "no_subject_evidence"),
    ("MSFT", "Apple supplier wins factory contract", "alpaca_news", "no_subject_evidence"),
    ("AAPL", "Apple supplier wins factory contract", "alpaca_news", "secondary_mention"),
    ("AAPL", "AAPL270617C00145000 interactive stock chart", "google_news_rss", "reference_page"),
    ("MSFT", "Microsoft and Apple partner on enterprise software", "finnhub", "issuer"),
    ("AAPL", "Microsoft and Apple partner on enterprise software", "finnhub", "issuer"),
    ("MS", "Morgan Stanley raises price target on Apple", "finnhub", "research_provider"),
    ("AAPL", "Morgan Stanley raises price target on Apple", "finnhub", "issuer"),
    ("SPY", "Federal Reserve announces a rate decision", "fed_rss", "market_context"),
    ("MU", "MU files 8-K", "sec_8-k", "structured"),
    ("MU", "", "sec_8-k", "missing_identity"),
    ("ZZXY", "Apple reports earnings", "unknown", "no_subject_evidence"),
    # issuer-subject@6: brand words shared with sister entities, punctuation, short names
    ("ETN", "Wolfe Research downgrades Eaton to peer perform", "alpaca_news", "issuer"),
    ("ETN", "Eaton Vance fund declares distribution", "alpaca_news", "no_subject_evidence"),
    ("KO", "BTIG Initiates Coverage of The Coca-Cola Company", "alpaca_news", "issuer"),
    ("TROW", "T. Rowe Price Group Executive Sells Shares", "alpaca_news", "issuer"),
    ("MHO", "M/I Homes, Inc. Announces Fourth Quarter Webcast", "alpaca_news", "issuer"),
    ("HPQ", "HP Inc. Implements PC Price Increases", "alpaca_news", "issuer"),
    ("HPQ", "Foundation Supports Education Through Scuderia Ferrari HP Partnership", "alpaca_news",
     "no_subject_evidence"),
    ("SO", "Morgan Stanley Adjusts Price Target on Southern Company", "alpaca_news", "issuer"),
    ("LULU", "lululemon Stock: Split At The Seams - Sell - Seeking Alpha", "google_news_rss", "issuer"),
    ("FLEX", "Traders flex their muscles as stocks rally", "finnhub", "no_subject_evidence"),
    # roles
    ("SPOT", "Morgan Stanley Maintains Bullish Rating and Raises Spotify Price Target", "alpaca_news", "issuer"),
    ("MS", "Morgan Stanley just named this multi-trillion-dollar stock a top pick", "finnhub", "research_provider"),
    ("VEEV", "Here is What to Know Beyond Why Veeva Systems Inc. (VEEV) is a Trending Stock", "finnhub", "issuer"),
    ("NGNE", "Neurogene President and CFO Jane Doe Appointed to REGENXBIO Board of Directors", "alpaca_news",
     "secondary_mention"),
    ("TSM", "InspireSemi Chip in Production at TSMC as Launch Doubles Pipeline", "finnhub", "secondary_mention"),
    ("RYTM", "AstraZeneca Could Be Undervalued Following Reported Rhythm Deal Talks", "finnhub", "issuer"),
    # different instruments
    ("BYD", "BYD (SEHK:1211) Unveils Whale As Overseas Growth Narrative Points To Undervaluation - Simply Wall St",
     "google_news_rss", "foreign_listing"),
    ("BLK", "BlackRock Greater Europe Investment Trust plc Announces Voting Rights", "alpaca_news", "fund_vehicle"),
    ("BLK", "BlackRock Launches New Income Fund", "alpaca_news", "issuer"),
    ("REG", "REG - Airtel Africa PLC - Launch of share buyback programme - TradingView", "google_news_rss",
     "reference_page"),
    ("RBRK", "Rubrik (RBRK) Stock Forecast and Price Target 2026 - MarketBeat", "google_news_rss", "reference_page"),
    # issuer-subject@7
    ("APO", "Anthropic in Talks With Goldman, Apollo, and Blackstone for $17 Billion Debt Deal", "alpaca_news", "issuer"),
    ("VRNS", "Proofpoint Launches $320 Million Debt Offering to Fund Varonis Acquisition", "alpaca_news", "issuer"),
    ("AAPL", "US Supreme Court Declines to Hear Apple-Masimo Patent Dispute", "alpaca_news", "issuer"),
    ("SYM", "After three sales, Inlet View plans to sell 6,000 Symbotic (SYM) shares - Stock Titan", "google_news_rss",
     "issuer"),
    ("DOO", "BRP (TSX:DOO) Renewed Its Share Buyback Program - Yahoo Finance", "google_news_rss", "issuer"),
    ("WMS", "Western Metallica Resources Corp. (TSXV: WMS) Provides Update", "finnhub", "foreign_listing"),
    ("CMC", "CMC Joint Stock Company (CVT.VN) Seasonal returns chart - Yahoo Finance", "google_news_rss",
     "reference_page"),
    ("BCS", "Barclays Downgrades Aston Martin Lagonda Global to Equalweight", "alpaca_news", "research_provider"),
    ("HSBC", "Volaris stock rating upgraded by HSBC on fuel costs - Investing.com", "google_news_rss",
     "research_provider"),
    ("TD", "TD Bank Revises Canadian Provincial Growth Forecasts Higher", "alpaca_news", "research_provider"),
    ("BX", "Blackstone to Exit Stake in Merlin Entertainments", "alpaca_news", "issuer"),
    ("BX", "Blackstone-Sponsored Nexus Select Trust Expands India Real Estate Portfolio", "alpaca_news",
     "secondary_mention"),
    ("META", "3 AI Stocks Leading the Market Rebound (META, APP, ANET) - Nasdaq", "google_news_rss", "roundup"),
    ("TOL", "The Zacks Analyst Blog Highlights Green Brick Partners, Toll Brothers and Smith Douglas Homes", "finnhub",
     "roundup"),
    ("IEP", "S&P Downgrades Icahn Enterprises Due to Portfolio Performance", "alpaca_news", "issuer"),
    ("OKTA", "Artisan Global Opportunities Fund Q3 2026 Portfolio Performance", "finnhub", "roundup"),
])
def test_subjects(ticker, headline, source, reason):
    assert subject_reason(ticker, headline, source) == reason


def test_body_url_and_provider_tags_cannot_supply_the_subject(tmp_path):
    from signals.news.relations import classify_news_relations
    from signals.news.live_scoring import score_headline

    stamp = pd.Timestamp("2026-12-21T15:30Z")
    df = pd.DataFrame({"ticker": ["NVDA", "AAPL"], "source": "alpaca_news", "headline": "Apple reports earnings",
                       "body": "Nvidia NVDA", "url": "https://example.test/NVDA", "timestamp": stamp}, index=[8, 8])
    assert classify_news_relations(df)["is_direct_catalyst"].tolist() == [0, 1]
    kept = screen_collection(df, archive_dir=tmp_path, observed_at=stamp)
    assert kept.ticker.tolist() == ["AAPL"]
    rejects = pd.read_parquet(next(tmp_path.glob("*.parquet")))
    assert rejects.ticker.tolist() == ["NVDA"]
    assert rejects.subject_reason.tolist() == ["no_subject_evidence"]
    assert score_headline(ticker="NVDA", headline="Apple reports earnings", body="NVDA")["status"] == "off_topic"


def test_structured_trial_must_name_its_lead_sponsor():
    rows = pd.DataFrame({"ticker": "PFE", "headline": "Trial NCT123 completed", "source": "clinicaltrials",
                         "summary": ["Phase=3 sponsor=Pfizer Inc", "Phase=3 sponsor=University hospital", None]})
    assert issuer_rows(rows).index.tolist() == [0]


def test_legacy_cache_reaggregation_excludes_off_topic_maximum_and_orphan(tmp_path):
    from signals.meta_context.build_news_signal import reaggregate_from_cache

    records, cache, output = (tmp_path / (n + ".parquet") for n in ("records", "cache", "daily"))
    meta = pd.DataFrame({"record_id": ["ok", "bad", "other"], "ticker": ["AAPL", "AAPL", "MU"],
                         "source": "finnhub", "headline": ["Apple wins contract", "AMD reports earnings", "AMD raises dividend"],
                         "summary": "", "catalyst_family": "company_news", "catalyst_subtype": "general"})
    meta.to_parquet(records)
    pd.DataFrame({"record_id": ["ok", "ok", "bad", "other", "missing"], "ticker": ["AAPL"] * 3 + ["MU", "NVDA"],
                  "source": "finnhub", "timestamp": pd.Timestamp("2026-12-21T15:30Z"),
                  "catalyst_score": [0.2, 0.2, 1.0, 1.0, 1.0]}).to_parquet(cache)
    out = reaggregate_from_cache(cache, output, records)
    assert out.ticker.tolist() == ["AAPL"]
    assert out.news_catalyst_score.tolist() == [0.2]
    assert out.news_catalyst_count.tolist() == [1]
    assert out.news_high_score_count.tolist() == [0]
