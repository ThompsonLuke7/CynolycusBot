"""Export the public performance record and source list for research.cynolycus.net.

    PYTHONPATH=. .venv/bin/python -m scripts.public_site.export            # write files only
    PYTHONPATH=. .venv/bin/python -m scripts.public_site.export --publish  # also commit and push them

Writes two files in the site repo: ``src/data/performance.json`` and ``src/data/sources.md``.
A push to that repo's ``main`` is a public deploy, so ``--publish`` is opt-in. Read-only
toward the broker and the ledgers.

What is public is an allowlist: every field below is named explicitly, and ledger rows are
never copied through. There are no dollar amounts, quantities, order ids, strikes or open
positions.

Data rules
* Alpaca is the source for every price, date and result. Our records only say which module placed
  an order (see ``broker_pnl.py``).
* Account: Alpaca end-of-day equity (the hub's daily basis), as percent change from the first point.
* SPY: SIP daily closes adjusted for splits and dividends, percent change from the same first
  session. A session missing from either series is an error, not a fill.
* Modules: realized P/L as percent of the account's STARTING equity, so modules add up. This is a
  contribution, not a return on the capital a module used.
* The activities must add up to the account's cash, or nothing is written.
* Everything stops at the account's latest end-of-day session before today.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from scripts.public_site.broker_pnl import OCC, Sale, _rows, cash_balance, fetch_activities, order_owners, replay
from UI.account_history import RANGES, AccountHistory, parse_points, session_date
from UI.trade_library import LEDGER_ROOT

REPO = Path(__file__).resolve().parents[2]
SITE = REPO.parent / "cynolycus-research"
SOURCES = REPO / "research" / "research_sources.md"
GITHUB_BLOB = "https://github.com/ThompsonLuke7/CynolycusBot/blob/main/"
OUTPUTS = ("src/data/performance.json", "src/data/sources.md")
PAGE = "src/pages/performance.astro"
ET = ZoneInfo("America/New_York")
CASH_TOLERANCE = 500.0  # dollars; fees post a day late

# Order here is display order. A ledger for a module not listed is an error, so a new module
# is published only on purpose.
MODULES: dict[str, tuple[str, str]] = {
    "spy_daytrader": ("SPY Intraday", "Same-day SPY options"),
    "intraday_structure": ("Intraday Structure", "Options traded around intraday price levels"),
    "multi_ticker_swing": ("Swing (30-minute)", "Multi-day trades from 30-minute bars"),
    "multi_ticker_swing_htf": ("Higher-Timeframe Swing", "Multi-day trades from 4-hour bars"),
    "momentum_expansion": ("Momentum", "Stocks ranked on momentum"),
    "meta_ranker": ("Meta Ranker", "Combines the other rankers' scores"),
    "dealer_ranker": ("Dealer Ranker", "Ranks stocks on options-dealer positioning"),
}

# First match wins.
EXIT_LABELS: tuple[tuple[str, str], ...] = (
    (r"^take_profit", "Profit target"),
    (r"trail", "Trailing stop"),
    (r"^(stop_|sl$|underlying_stop|restored_unknown_loss_cut)", "Stop loss"),
    (r"^(horizon|maximum setup duration)", "Time limit"),
    (r"^invalidation", "Setup invalidated"),
    (r"extension", "Target extension ended"),
    (r"^dropped_out", "Dropped from ranking"),
    (r"^expired", "Expired"),
    (r"^(expiring|expiry|restored_unknown_expiring)", "Near expiry"),
    (r"end-of-day", "End of day"),
    (r"^close$", "Closed by module"),
)

# Source groups that describe private material rather than published research.
PRIVATE_SOURCE_GROUPS = re.compile(r"\bpersonal\b|source conversation", re.I)
FORBIDDEN_TEXT = re.compile(r"(?<![\w.])/home/[a-z]\w*|[\w.+-]+@(?:gmail|outlook|yahoo)\.com|(?:api|app)[_-]?(?:key|secret)\s*[=:]", re.I)


def exit_label(reason: str) -> str:
    return next((label for pat, label in EXIT_LABELS if re.search(pat, reason or "")), "Other")


# ---- account and SPY -------------------------------------------------------------------

def account_section(points: list[tuple[int, float]]) -> tuple[dict, float]:
    if len(points) < 2:
        raise ValueError(f"account history has {len(points)} points; nothing to publish")
    start = points[0][1]
    if start <= 0:
        raise ValueError(f"account history starts at {start}")
    series = [[session_date(ts).isoformat(), round((v / start - 1) * 100, 3)] for ts, v in points]
    if len({d for d, _ in series}) != len(series):
        raise ValueError("account history has two points for one session")
    return {"series": series}, start


def spy_series(bars: list[dict[str, Any]], sessions: list[str]) -> list[list]:
    closes = {datetime.fromisoformat(b["t"].replace("Z", "+00:00")).astimezone(ET).date().isoformat(): float(b["c"])
              for b in bars}
    missing = [s for s in sessions if s not in closes]
    extra = [d for d in closes if sessions[0] < d < sessions[-1] and d not in set(sessions)]
    if missing or extra:
        raise ValueError(f"SPY and account sessions differ: SPY lacks {missing}, account lacks {extra}")
    base = closes[sessions[0]]
    return [[s, round((closes[s] / base - 1) * 100, 3)] for s in sessions]


# ---- modules ---------------------------------------------------------------------------

def exit_reasons(ledger_root: Path) -> dict[str, str]:
    return {str(r["order_id"]): str(r.get("exit_reason") or "")
            for path in sorted(ledger_root.glob("*/closed_trades.jsonl")) for r in _rows(path) if r.get("order_id")}


def _why(sale: Sale, reasons: dict[str, str]) -> str:
    contract = OCC.match(sale.symbol)
    if sale.order_id is None:
        return "Expired" if contract else "Merger"
    if reasons.get(sale.order_id):
        return exit_label(reasons[sale.order_id])
    # The broker sells some options itself on expiry day.
    if contract and contract.group(2) == sale.day.strftime("%y%m%d"):
        return "Near expiry"
    return "Not recorded"


def _trade(sale: Sale, start: float, reasons: dict[str, str]) -> dict[str, Any]:
    contract = OCC.match(sale.symbol)
    return {
        "closed": sale.day.isoformat(),
        "opened": sale.opened.isoformat() if sale.opened else None,
        "ticker": contract.group(1) if contract else sale.symbol,
        "type": {"C": "Call", "P": "Put"}[contract.group(3)] if contract else "Stock",
        "return": round(sale.pnl / sale.cost * 100, 1) if sale.cost > 0 else None,
        "impact": round(sale.pnl / start * 100, 4),
        "exit": _why(sale, reasons),
    }


def module_sections(sales: list[Sale], start: float, sessions: list[str],
                    reasons: dict[str, str]) -> list[dict[str, Any]]:
    unknown = {s.module for s in sales} - set(MODULES) - {None}
    if unknown:
        raise ValueError(f"sales by unlisted module(s) {sorted(unknown)}; add to MODULES to publish")
    first, last = sessions[0], sessions[-1]
    out = []
    for key, (label, about) in MODULES.items():
        mine = [s for s in sales if s.module == key and s.day.isoformat() <= last]
        daily: dict[str, float] = defaultdict(float)
        for s in mine:
            if s.day.isoformat() < first:
                raise ValueError(f"{key} {s.symbol} sale on {s.day} predates the account")
            # An expiry can settle outside a session; it counts on the next one.
            daily[next(d for d in sessions if d >= s.day.isoformat())] += s.pnl
        total, series = 0.0, []
        for day in sessions:
            total += daily.get(day, 0.0)
            series.append([day, round(total / start * 100, 4)])
        rows = sorted((_trade(s, start, reasons) for s in mine), key=lambda t: (t["closed"], t["ticker"]), reverse=True)
        out.append({
            "key": key, "label": label, "about": about, "series": series,
            "contribution": series[-1][1],
            "closed": len(rows),
            "win_rate": round(100 * sum(s.pnl > 0 for s in mine) / len(mine), 1) if mine else None,
            "last_closed": rows[0]["closed"] if rows else None,
            "trades": rows,
        })
    return out


# ---- sources ---------------------------------------------------------------------------

def public_sources(text: str, tracked: set[str]) -> str:
    """The source index without private groups; repo links point at GitHub, or become plain text."""
    groups = re.split(r"(?m)^(?=## )", text)[1:]
    if not groups:
        raise ValueError("research_sources.md has no dated groups")
    kept = [g for g in groups if not PRIVATE_SOURCE_GROUPS.search(g.splitlines()[0])]

    def relink(m: re.Match) -> str:
        label, target = m.group(1), m.group(2)
        if re.match(r"https?://", target):
            return m.group(0)
        path, _, frag = target.partition("#")
        full = (SOURCES.parent / path).resolve()
        rel = full.relative_to(REPO).as_posix() if full.is_relative_to(REPO) else None
        if rel not in tracked:
            return label
        return f"[{label}]({GITHUB_BLOB}{rel}{'#' + frag if frag else ''})"

    body = "".join(sorted(kept, key=lambda g: g[3:13], reverse=True))
    return re.sub(r"\[([^\[\]]+)\]\(([^()\s]+)\)", relink, body).rstrip() + "\n"


# ---- assembly --------------------------------------------------------------------------

def broker_sales(client: Any) -> list[Sale]:
    activities = fetch_activities(client)
    cash = float(client._request("GET", f"{client._trading_base}/v2/account")["cash"])
    gap = cash - cash_balance(activities)
    if abs(gap) > CASH_TOLERANCE:
        raise ValueError(f"Alpaca's activities miss its cash balance by {gap:,.2f}")
    return replay(activities, order_owners(LEDGER_ROOT))[0]


def build_performance(history: AccountHistory, client: Any, now: datetime) -> dict[str, Any]:
    points, _ = parse_points(history._raw(RANGES["ALL"]))
    today = now.astimezone(ET).date()  # not final until the next morning
    account, start = account_section([p for p in points if session_date(p[0]) < today])
    sessions = [d for d, _ in account["series"]]
    raw = client.get_stock_bars(symbols="SPY", timeframe="1Day", feed="sip", adjustment="all",
                                start=sessions[0],
                                end=f"{sessions[-1]}T23:59:00Z")  # a bare date would cover that whole day
    if raw.get("next_page_token"):
        raise ValueError("SPY daily bars came back in more than one page")
    sales = broker_sales(client)
    modules = module_sections(sales, start, sessions, exit_reasons(LEDGER_ROOT))
    unowned = [s for s in sales if s.module is None and s.day.isoformat() <= sessions[-1]]
    print(f"sales with no known module: {len(unowned)}, {sum(s.pnl for s in unowned) / start:.2%} of starting equity")
    return {
        "schema": 2,
        "generated_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "as_of": sessions[-1],
        "account": account,
        "spy": spy_series(raw["bars"]["SPY"], sessions),
        "modules": modules,
    }


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def check_site(site: Path) -> None:
    """Refuse to publish unless a push would carry only exported data to a site that has the page."""
    if _git(site, "branch", "--show-current").strip() != "main":
        raise SystemExit("site repo is not on main; not publishing")
    _git(site, "pull", "--ff-only")
    if not _git(site, "ls-tree", "origin/main", "--", PAGE).strip():
        raise SystemExit("the performance page has not been pushed yet; not publishing")
    waiting = set(_git(site, "diff", "--name-only", "origin/main", "HEAD").split()) - set(OUTPUTS)
    if waiting:
        raise SystemExit(f"site repo has unpushed commits touching {sorted(waiting)}; not publishing them")


def publish(site: Path, as_of: str) -> bool:
    """Commit only the exported files and push. Returns False when nothing changed."""
    if not _git(site, "status", "--porcelain", "--", *OUTPUTS).strip():
        return False
    _git(site, "add", "--", *OUTPUTS)
    _git(site, "commit", "-m", f"Update performance record through {as_of}", "--", *OUTPUTS)
    _git(site, "push", "origin", "main")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", type=Path, default=SITE)
    ap.add_argument("--publish", action="store_true", help="commit and push: this updates the public site")
    args = ap.parse_args()

    if args.publish:  # fail before any work if the push could not succeed
        check_site(args.site)

    from core.API.Alpaca_API.options.options_api import AlpacaOptionsClient

    history = AccountHistory.from_env()
    if history.account != "paper":
        raise SystemExit("the configured account is not the paper account; refusing to export")
    perf = build_performance(history, AlpacaOptionsClient(env_file=".env"), datetime.now(timezone.utc))
    texts = (json.dumps(perf, separators=(",", ":"), allow_nan=False) + "\n",
             public_sources(SOURCES.read_text(encoding="utf-8"), set(_git(REPO, "ls-files", "research").splitlines())))
    for name, text in zip(OUTPUTS, texts):
        if hit := FORBIDDEN_TEXT.search(text):
            raise SystemExit(f"{name} contains private-looking text at offset {hit.start()}; nothing written")
    for name, text in zip(OUTPUTS, texts):
        path = args.site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path} ({len(text) / 1024:.0f} KB)")
    print(f"as of {perf['as_of']}: account {perf['account']['series'][-1][1]}%, SPY {perf['spy'][-1][1]}%")
    for m in perf["modules"]:
        print(f"  {m['label']:<26} {m['contribution']:>8.3f}%  closed {m['closed']:>4}  win {m['win_rate']}%")
    if args.publish:
        print("pushed" if publish(args.site, perf["as_of"]) else "no change to publish")


if __name__ == "__main__":
    main()
