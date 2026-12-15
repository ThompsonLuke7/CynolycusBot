# schwab_client.py

import argparse
import json
import os
import threading
from pathlib import Path
from datetime import datetime

from dotenv import dotenv_values
from schwab.auth import client_from_manual_flow, client_from_token_file
from schwab.orders.equities import equity_buy_market, equity_sell_market
import httpx

CALLBACK_URL = "https://127.0.0.1"     # EXACTLY matches your app's callback URL
TOKEN_PATH = Path(__file__).resolve().with_name("schwab_token.json")       # where schwab-py will store the token
ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
KEY_VAR, SECRET_VAR = "SCHWAB_API_KEY", "SCHWAB_APP_SECRET"


def _app_credentials(env_path: Path | None = None) -> tuple[str, str]:
    """The Schwab developer app's key and secret: process environment first, then the repo's .env.

    These identify the app and never change on the weekly ``--reauth`` (that only renews
    ``schwab_token.json``); they change only when regenerated in the Schwab developer portal.
    Read with python-dotenv rather than a repo helper because this file also runs as a plain
    script, where ``core`` is not importable.
    """
    env_path = ENV_PATH if env_path is None else env_path
    file_values = dotenv_values(env_path) if env_path.exists() else {}

    def get(name: str) -> str:
        return str(os.environ.get(name) or file_values.get(name) or "").strip()

    key, secret = get(KEY_VAR), get(SECRET_VAR)
    missing = [name for name, value in ((KEY_VAR, key), (SECRET_VAR, secret)) if not value]
    if missing:
        raise RuntimeError(f"Schwab app credentials missing: set {' and '.join(missing)} in the environment "
                           f"or in {env_path}")
    return key, secret


def _backup_existing_token() -> Path | None:
    if not TOKEN_PATH.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    backup_path = TOKEN_PATH.with_name(f"{TOKEN_PATH.stem}.invalid_{stamp}{TOKEN_PATH.suffix}")
    TOKEN_PATH.replace(backup_path)
    return backup_path


# Schwab's refresh tokens are single-use/rotating: loading the token file can
# silently refresh-and-rewrite it. The dealer-positioning capture runs up to
# 8 threads in this same process, each historically building its own
# SchwabClient() per symbol/scope task (thousands of times a night). Without
# a shared, locked client, concurrent loads race on the same refresh token —
# one thread's refresh invalidates the token the others already have in
# memory, and all of them fall through to schwab-py's interactive manual
# login flow at once (observed 2026-07-22: 8 simultaneous "Redirect URL>"
# prompts, nothing able to answer any of them, blocking every Schwab-backed
# job for the rest of the day). Caching one client per process for the
# common (non-force_manual) path removes the race entirely.
_client_lock = threading.Lock()
_cached_client = None
#: creation_timestamp of the refresh token the cached client was loaded from. A
#: different value on disk means a re-auth happened elsewhere and the cached
#: client's refresh token is dead (2026-12-10: the 12-14 10:08 ET expiry falls
#: mid-session, and the in-server dealer runner could only recover by restart).
_cached_generation: float | None = None


def _token_generation() -> float | None:
    """Current refresh-token generation on disk; ``None`` when unknown (also when this
    module runs as a script without the repo root on ``sys.path``)."""
    try:
        from core.schwab_token_status import token_generation

        return token_generation(TOKEN_PATH)
    except Exception:  # noqa: BLE001
        return None


def reset_cached_client() -> None:
    """Forget this process's client so the next SchwabClient() reloads schwab_token.json from disk.

    A long-running process (the stream recorder) otherwise keeps the client it loaded at startup. After the weekly
    re-auth in another process its refresh token is dead, and every reconnect failed with invalid_grant until a
    manual restart (2026-12-07: re-auth at 10:08 ET, recorder dark from 10:37 ET)."""
    global _cached_client, _cached_generation
    with _client_lock:
        _cached_client = None
        _cached_generation = None


def _reauth_command() -> str:
    """The operator-facing fix, taken from the canonical constant when reachable.

    This module is also run directly (``python core/API/Schwab_API/schwab_client.py
    --reauth``), where the repo root is not on ``sys.path``, so the import has to
    be local and optional.
    """
    try:
        from core.schwab_token_status import REAUTH_COMMAND

        return REAUTH_COMMAND
    except Exception:  # noqa: BLE001 - the message must never mask the real error
        return ".venv/bin/python core/API/Schwab_API/schwab_client.py --reauth"


def _create_or_load_client(force_manual: bool = False):
    """
    Uses schwab-py's helpers to either:
    - Create a new token via a manual browser flow (first run), or
    - Load & refresh an existing token from disk (later runs).
    """
    global _cached_client, _cached_generation
    if not force_manual:
        with _client_lock:
            if _cached_client is not None:
                generation = _token_generation()
                if generation is None or generation == _cached_generation:
                    return _cached_client
                # A new login since this client was loaded: reload from disk below.
                _cached_client = None
            if not TOKEN_PATH.exists():
                # Never fall through to the interactive flow on this path. Its
                # callers are unattended (combined_server threads, nightly jobs,
                # the dealer capture) and have no usable stdin: schwab-py's
                # `input('Redirect URL> ')` either blocks forever or dies with
                # EOFError deep inside a worker thread. That is exactly what
                # happened on 2026-08-24, when an interrupted re-auth left no
                # token file behind and the dealer runner crashed on startup.
                # Fail fast, naming the fix, so the operator sees the cause.
                raise RuntimeError(
                    f"Schwab token file not found at {TOKEN_PATH}. Interactive login "
                    f"cannot run in an unattended process. Re-auth with: {_reauth_command()}"
                )
            api_key, app_secret = _app_credentials()
            _cached_generation = _token_generation()
            _cached_client = client_from_token_file(
                token_path=str(TOKEN_PATH),
                api_key=api_key,
                app_secret=app_secret
            )
            return _cached_client

    # force_manual: an explicit, deliberate reauth request (e.g. `--reauth`).
    # The browser login writes to a PENDING file; the live token is backed up and
    # replaced only once the login has succeeded. Moving the live token aside first
    # left no token at all whenever a login was abandoned: 2026-08-24, and again
    # 2026-11-13 00:12, when every Schwab job and the personal page failed until the
    # moved-aside (still valid) token was restored by hand.
    api_key, app_secret = _app_credentials()
    pending = TOKEN_PATH.with_name(f"{TOKEN_PATH.stem}.pending{TOKEN_PATH.suffix}")
    pending.unlink(missing_ok=True)
    try:
        client_from_manual_flow(
            api_key=api_key,
            app_secret=app_secret,
            callback_url=CALLBACK_URL,
            token_path=str(pending)
        )
        if not pending.exists():
            raise RuntimeError("Schwab login returned without writing a token; the current token was left in place.")
        backup_path = _backup_existing_token()
        if backup_path is not None:
            print(f"Backed up existing token file to: {backup_path}")
        pending.replace(TOKEN_PATH)
    finally:
        pending.unlink(missing_ok=True)   # abandoned or failed login: the live token is untouched
    # Load from the live path so later access-token refreshes rewrite schwab_token.json,
    # and cache it so any later non-forced call in this process reuses it.
    client = client_from_token_file(token_path=str(TOKEN_PATH), api_key=api_key, app_secret=app_secret)
    with _client_lock:
        _cached_client = client
        _cached_generation = _token_generation()
    return client


class SchwabClient:
    def __init__(self, force_manual: bool = False):
        # This is a schwab.client.Client under the hood
        self.client = _create_or_load_client(force_manual=force_manual)

    # ================================
    # GET ACCOUNT HASHES
    # ================================
    def get_account_numbers(self):
        resp = self.client.get_account_numbers()
        # Raise nice error if Schwab returns anything other than 200
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Error getting account numbers: {e.response.status_code} {e.response.text}"
            ) from e

        return resp.json()

    # ================================
    # GET QUOTES
    # ================================
    def get_quotes(self, symbols):
        # schwab-py accepts list or string; normalize to list
        if isinstance(symbols, str):
            symbols = [symbols]

        resp = self.client.get_quotes(symbols)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Error getting quotes: {e.response.status_code} {e.response.text}"
            ) from e

        return resp.json()

    def get_stream_account_id(self, preferred_hash: str | None = None) -> str:
        accounts = self.get_account_numbers()
        if not isinstance(accounts, list) or not accounts:
            raise RuntimeError("No Schwab accounts available for stream authentication.")

        def _extract_account_number(item: object) -> str | None:
            if not isinstance(item, dict):
                return None
            raw = item.get("accountNumber") or item.get("accountId")
            if raw is None:
                return None
            text = str(raw).strip()
            return text or None

        preferred_hash_text = str(preferred_hash).strip() if preferred_hash is not None else ""
        if preferred_hash_text:
            for item in accounts:
                if not isinstance(item, dict):
                    continue
                if str(item.get("hashValue", "")).strip() != preferred_hash_text:
                    continue
                account_number = _extract_account_number(item)
                if account_number is not None:
                    return account_number

        for item in accounts:
            account_number = _extract_account_number(item)
            if account_number is not None:
                return account_number

        raise RuntimeError("Schwab accounts response did not include a usable account number.")

    # ================================
    # PLACE SIMPLE MARKET ORDER
    # ================================
    def place_order_market(self, account_hash, symbol, quantity, instruction="BUY"):
        """
        instruction = "BUY" or "SELL"
        quantity    = integer number of shares
        Uses schwab-py's equity order templates under the hood.
        """
        if instruction.upper() == "BUY":
            order_spec = equity_buy_market(symbol, quantity)
        elif instruction.upper() == "SELL":
            order_spec = equity_sell_market(symbol, quantity)
        else:
            raise ValueError("instruction must be 'BUY' or 'SELL'")

        resp = self.client.place_order(account_hash, order_spec)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise RuntimeError(
                f"Order failed: {e.response.status_code} {e.response.text}"
            ) from e

        # Schwab includes order location / id in headers
        return {
            "status": "submitted",
            "status_code": resp.status_code,
            "location": resp.headers.get("Location", "N/A"),
        }


# Quick smoke test if you run this file directly:
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create/load a Schwab client and optionally force fresh auth.")
    parser.add_argument(
        "--reauth",
        action="store_true",
        help="Ignore the current token file, back it up, and force a fresh browser login flow.",
    )
    args = parser.parse_args()

    c = SchwabClient(force_manual=args.reauth)
    accounts = c.get_account_numbers()
    print("Accounts:")
    print(json.dumps(accounts, indent=2))

    quotes = c.get_quotes(["SPY", "NVDA"])
    print("\nQuotes:")
    print(json.dumps(quotes, indent=2))
