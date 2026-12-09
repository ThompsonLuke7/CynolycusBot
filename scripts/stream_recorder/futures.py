"""Futures and market-internals universe for the Schwab recorders, plus contract-month helpers.

Schwab is the only source we have for CME/CBOT/NYMEX/COMEX futures: Alpaca serves no exchange-traded futures.
Schwab gives futures at the top of the book only (best bid/ask with sizes, last trade, cumulative volume, open
interest), conflated to about one update per second. There is no futures depth and no time and sales
(probe and sources: research/futures_feed_2026-12-07/README.md).

Every symbol below was answered by Schwab's quotes endpoint on 2026-12-07. Schwab refused /DX (ICE dollar index),
/VX and /VXM (CFE VIX futures) and the explicit /VX months, so the VIX term structure comes from the $VIX9D/$VIX/
$VIX3M indices and the dollar from the FX futures (/6E /6J /6B /6C carry about 92% of the dollar index weight).

A root such as /ES streams Schwab's "active" contract (the snapshot's FUTURE_ACTIVE_SYMBOL, e.g. /ESZ26). Schwab
decides when the active contract rolls, so for /ES and /NQ the recorder also streams the explicit front and next
quarterly contracts: the roll and the calendar spread are then on record whatever Schwab's root points at.
"""
from __future__ import annotations

import re

FUTURES_GROUPS: dict[str, tuple[str, ...]] = {
    # Size and style: small caps (RTY) and tech (NQ) against the S&P (ES); Dow (YM) for the price-weighted blue chips.
    # The micros trade the same index with mostly retail size, so their share of volume is a participation gauge.
    "equity_index": ("/ES", "/NQ", "/RTY", "/YM", "/MES", "/MNQ"),
    # The Treasury curve from 2 to 30 years, plus SOFR (the market's policy-rate path).
    "rates": ("/ZT", "/ZF", "/ZN", "/ZB", "/UB", "/SR3"),
    # The dollar against the euro, yen, pound and Canadian dollar; the Australian dollar as a risk-appetite gauge.
    "fx": ("/6E", "/6J", "/6B", "/6C", "/6A"),
    # Oil, natural gas, gasoline and heating oil (inflation and growth inputs).
    "energy": ("/CL", "/NG", "/RB", "/HO"),
    # Gold and silver (real-rate and fear hedges), copper and platinum (industrial demand).
    "metals": ("/GC", "/SI", "/HG", "/PL"),
    # Bitcoin and ether trade nearly around the clock: a risk-appetite read when stocks are shut.
    "crypto": ("/BTC", "/ETH"),
}
FUTURES_ROOTS: tuple[str, ...] = tuple(s for group in FUTURES_GROUPS.values() for s in group)

# Also stream the explicit front and next quarterly contracts for these roots.
CALENDAR_ROOTS: tuple[str, ...] = ("/ES", "/NQ")

# Schwab index symbols on LEVELONE_EQUITIES: the cash indices, the VIX term structure and NYSE/Nasdaq internals.
# $TICK = upticks minus downticks across NYSE stocks; $ADD = advancing minus declining issues; $TRIN = Arms index;
# $VOLD / $UVOL / $DVOL = up minus down volume and its two legs. The Q variants are Nasdaq. Schwab refused $ADDQ and
# $VOLDQ.
MARKET_INDICES: tuple[str, ...] = ("$SPX", "$NDX", "$RUT", "$DJI", "$VIX", "$VIX9D", "$VIX3M", "$VVIX",
                                   "$TICK", "$TICKQ", "$ADD", "$TRIN", "$TRINQ", "$VOLD", "$UVOL", "$DVOL")

# Index symbols that stream live but have no Schwab price history at all (minute or daily; 2026-12-07).
NO_HISTORY: tuple[str, ...] = ("$TICKQ", "$TRINQ")

QUARTERLY_MONTHS = "HMUZ"
MONTH_CODES = "FGHJKMNQUVXZ"


def split_contract(contract: str) -> tuple[str, str, int]:
    """'/ESZ26' -> ('/ES', 'Z', 26). Raises ValueError on anything that is not root + month code + 2-digit year."""
    m = re.fullmatch(r"(/[A-Z0-9]+?)([FGHJKMNQUVXZ])(\d{2})", contract)
    if not m:
        raise ValueError(f"not a futures contract symbol: {contract!r}")
    return m.group(1), m.group(2), int(m.group(3))


def next_quarterly(contract: str) -> str:
    """The next quarterly (Mar/Jun/Sep/Dec) contract after a quarterly contract: '/ESZ26' -> '/ESH27'."""
    root, code, year = split_contract(contract)
    if code not in QUARTERLY_MONTHS:
        raise ValueError(f"{contract} is not a quarterly contract")
    i = QUARTERLY_MONTHS.index(code)
    if i == len(QUARTERLY_MONTHS) - 1:
        return f"{root}{QUARTERLY_MONTHS[0]}{(year + 1) % 100:02d}"
    return f"{root}{QUARTERLY_MONTHS[i + 1]}{year:02d}"


def active_contracts(quotes: dict, roots: tuple[str, ...] | list[str]) -> dict[str, str]:
    """Root -> active contract from a Schwab /quotes response, which keys a root request by the active contract."""
    out: dict[str, str] = {}
    for key in quotes:
        try:
            root, _, _ = split_contract(key)
        except ValueError:
            continue
        if root in roots:
            out[root] = key
    return out


def calendar_contracts(client, roots: tuple[str, ...] | list[str] = CALENDAR_ROOTS) -> list[str]:
    """Explicit [front, next] quarterly contracts for each root, from Schwab's quote of the root right now."""
    if not roots:
        return []
    resp = client.get_quotes(list(roots))
    resp.raise_for_status()
    active = active_contracts(resp.json(), roots)
    missing = [r for r in roots if r not in active]
    if missing:
        raise RuntimeError(f"no active contract in Schwab's quote for {missing}")
    return [c for root in roots for c in (active[root], next_quarterly(active[root]))]
