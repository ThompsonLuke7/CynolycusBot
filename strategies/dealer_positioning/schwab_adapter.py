from __future__ import annotations

import time
from datetime import date
from typing import Any

from strategies.dealer_positioning.chain import target_expiration_dates
from strategies.dealer_positioning.config import DealerPositioningConfig

_MAX_RATE_LIMIT_RETRIES = 2
_DEFAULT_RETRY_AFTER_SECONDS = 2.0


def _retry_after_seconds(resp: Any) -> float:
    headers = getattr(resp, "headers", None)
    raw = headers.get("Retry-After") if headers else None
    if raw is None:
        return _DEFAULT_RETRY_AFTER_SECONDS
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return _DEFAULT_RETRY_AFTER_SECONDS


class SchwabDealerDataClient:
    """Small adapter around the repo's Schwab client.

    The schwab package is optional in this environment, so import happens only
    when the live runner starts.
    """

    def __init__(self, config: DealerPositioningConfig) -> None:
        from core.API.Schwab_API.schwab_client import SchwabClient

        self._client = SchwabClient()
        self._config = config

    def get_quote_price(self, symbol: str) -> float | None:
        symbol = schwab_symbol(symbol)
        quotes = self._client.get_quotes([symbol])
        item = quotes.get(symbol) if isinstance(quotes, dict) else None
        if not isinstance(item, dict):
            return None
        quote = item.get("quote") if isinstance(item.get("quote"), dict) else item
        for key in ("lastPrice", "mark", "closePrice", "regularMarketLastPrice"):
            raw = quote.get(key)
            if raw is not None:
                try:
                    return float(raw)
                except (TypeError, ValueError):
                    continue
        return None

    def get_option_chain(
        self,
        symbol: str,
        ref_date: date,
        *,
        from_date: date | None = None,
        to_date: date | None = None,
    ) -> dict[str, Any]:
        if from_date is None or to_date is None:
            start, end = target_expiration_dates(ref_date, self._config.dte_offsets)
        else:
            start, end = from_date, to_date
        raw_client = getattr(self._client, "client", None)
        if raw_client is None or not hasattr(raw_client, "get_option_chain"):
            raise RuntimeError("Schwab client does not expose get_option_chain; install/update schwab-py.")

        candidates = _chain_symbol_candidates(symbol)
        options = getattr(raw_client, "Options", None)
        contract_type = getattr(getattr(options, "ContractType", None), "ALL", "ALL")
        strategy = getattr(getattr(options, "Strategy", None), "SINGLE", "SINGLE")
        tried: list[str] = []
        last_error: str | None = None
        for chain_symbol in candidates:
            tried.append(chain_symbol)
            resp = None
            for attempt in range(_MAX_RATE_LIMIT_RETRIES + 1):
                resp = raw_client.get_option_chain(
                    symbol=chain_symbol,
                    contract_type=contract_type,
                    strike_count=self._config.chain_strike_count,
                    include_underlying_quote=True,
                    strategy=strategy,
                    from_date=start,
                    to_date=end,
                )
                if int(resp.status_code) != 429 or attempt == _MAX_RATE_LIMIT_RETRIES:
                    break
                # Schwab's chain endpoint rate-limits under load (observed live:
                # SPY/IWM/SLV/QQQ 429s during the RTH poll window); a couple of
                # short backoff-and-retry attempts recover most of these instead
                # of dropping the whole poll cycle for that symbol.
                time.sleep(_retry_after_seconds(resp))
            if 200 <= int(resp.status_code) < 300:
                payload = resp.json()
                if isinstance(payload, dict):
                    payload["_requested_symbol"] = symbol.upper()
                    payload["_chain_symbol"] = chain_symbol
                return payload
            body = ""
            try:
                body = (resp.text or "")[:300]
            except Exception:
                body = ""
            last_error = f"{resp.status_code} {body}".strip()

        raise RuntimeError(
            f"Schwab chain lookup failed for {symbol.upper()} after trying {tried}: {last_error or 'unknown error'}"
        )


# Cash-settled index options are served under the index symbol with a leading "$"
# ($SPX returns both SPX and SPXW contracts). The bare root ("SPX") returns HTTP 400
# "Check Param Values". Verified 2026-12-07 with the poller's exact parameters:
# $SPX (SPXW), $NDX (NDXP), $RUT (RUTW), $VIX (VIX, VIXW) and $XSP all return 200.
_INDEX_SCHWAB_SYMBOLS = {
    "SPX": "$SPX", "SPXW": "$SPX",
    "NDX": "$NDX", "NDXP": "$NDX",
    "RUT": "$RUT", "RUTW": "$RUT",
    "VIX": "$VIX", "VIXW": "$VIX",
    "XSP": "$XSP",
}


def schwab_symbol(symbol: str) -> str:
    """Schwab quote/chain symbol for a ticker or index root ("SPX" -> "$SPX")."""
    upper = symbol.strip().upper().lstrip("^")
    return _INDEX_SCHWAB_SYMBOLS.get(upper, upper)


def _chain_symbol_candidates(symbol: str) -> list[str]:
    return [schwab_symbol(symbol)]
