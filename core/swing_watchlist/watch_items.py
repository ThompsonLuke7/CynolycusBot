"""The user's own swing watch notes: a ticker, why it is interesting, and which setup to wait for.

Everything lives under ``Data/personal/swing_watch/`` (gitignored):
  items.json     current notes, rewritten atomically on every change
  events.jsonl   append-only log (created, updated, ready, closed, deleted) so noted ideas can be
                 reviewed later against what the stock did
  images/        chart photos or screenshots attached to a note

A note is checked against the same setup rules as the scan (``core.swing_watchlist.setups``). It is
"ready" when the setup it waits for is live at the session's close, or on the forming bar during the
session (provisional until the close).

Separately, ``move_check`` raises an ALERT when a watched name starts climbing with fuel behind it: up at
least ``MOVE_UP_ATR`` from the prior close (or ``MOVE_OFF_LOW_ATR`` off today's low and above the open), holding
the top half of the day's range, on ``MOVE_RVOL``x normal volume for the time of day or with a catalyst since the
prior close (an earnings report, or a headline of a specific catalyst type; general company news does not count).
Thresholds are hand-set, not fitted; each alert is logged once per session (events.jsonl) so they can be scored.
"""
from __future__ import annotations

import base64
import json
import re
import threading
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from core.calendar import is_trading_day, next_trading_day, prev_trading_day
from core.personal_portfolio.data import normalize_ticker
from core.swing_watchlist.setups import STATES_ACTIVE

ET = ZoneInfo("America/New_York")
REPO = Path(__file__).resolve().parents[2]
WATCH_DIR = REPO / "Data" / "personal" / "swing_watch"

SETUPS = {
    "reversal": "Bottoming / reversal (swing-low pivot)",
    "pullback": "Pullback to support in an uptrend",
    "breakout": "Breakout / continuation",
    "level": "Price level",
    "any": "Any setup",
}
# Words in a note that suggest the setup to wait for; the page pre-selects it, the user decides.
SETUP_KEYWORDS = {
    "reversal": ["bottom", "reversal", "reverse", "bounce", "pivot", "capitulat", "oversold", "er drop",
                 "earnings drop", "washout", "flush", "double bottom", "swing low"],
    "pullback": ["pullback", "pull back", "dip", "retest", "support", "ema", "moving average", "50 day",
                 "200 day", "back to"],
    "breakout": ["breakout", "break out", "continuation", "flag", "new high", "ath", "all time high", "base",
                 "squeeze", "momentum"],
}
STATUSES = ("active", "done", "dismissed")
DEFAULT_SESSIONS = 15
MAX_SESSIONS = 60
MAX_NOTE = 2000
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 4 * 1024 * 1024
IMAGE_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
IMAGE_NAME_RE = re.compile(r"^[0-9a-f]{12}_[0-9a-f]{8}\.(png|jpg|webp)$")
ITEM_ID_RE = re.compile(r"^[0-9a-f]{12}$")
LEVEL_BAND_ATR = 0.1      # a level counts as reached within 0.1 ATR (tolerance band, not equality)
NEAR_LEVEL_ATR = 1.0      # within 1 ATR of the level = setting up
MOVE_VERSION = "watch-move@1"
MOVE_UP_ATR = 0.5         # climbing: up >= 0.5 ATR (prior session's ATR) from the prior close ...
MOVE_OFF_LOW_ATR = 1.0    # ... or >= 1 ATR off today's low and above today's open
MOVE_MIN_CLV = 0.5        # and holding the top half of today's range (not a spike that already faded)
MOVE_RVOL = 1.5           # fuel: volume >= 1.5x normal for this time of day ...
                          # ... or a catalyst since the prior close: earnings, or a catalyst-type headline


def suggest_setup(note: str) -> str | None:
    text = (note or "").lower()
    best, hits = None, 0
    for setup, words in SETUP_KEYWORDS.items():
        n = sum(w in text for w in words)
        if n > hits:
            best, hits = setup, n
    return best


def session_of(now: datetime) -> date:
    """The session a note made at ``now`` belongs to: today on a trading day, else the last session."""
    d = now.astimezone(ET).date()
    return d if is_trading_day(d) else prev_trading_day(d)


def add_sessions(d: date, n: int) -> date:
    for _ in range(n):
        d = next_trading_day(d)
    return d


def _image_ext(mime: str, raw: bytes) -> str:
    ext = IMAGE_TYPES.get(mime)
    if ext is None:
        raise ValueError("images must be PNG, JPEG or WebP")
    ok = ((ext == ".png" and raw.startswith(b"\x89PNG\r\n\x1a\n")) or (ext == ".jpg" and raw.startswith(b"\xff\xd8\xff"))
          or (ext == ".webp" and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"))
    if not ok:
        raise ValueError("image content does not match its type")
    return ext


def _clean_level(level) -> float | None:
    if level in (None, ""):
        return None
    x = float(level)
    if not (x > 0 and x < 1e7):
        raise ValueError("level must be a positive price")
    return x


class WatchStore:
    """Thread-safe store of watch notes. ``base`` defaults to Data/personal/swing_watch."""

    def __init__(self, base: Path | None = None) -> None:
        self.base = Path(base) if base else WATCH_DIR
        self._lock = threading.Lock()

    # ---- files ----
    @property
    def items_path(self) -> Path:
        return self.base / "items.json"

    @property
    def images_dir(self) -> Path:
        return self.base / "images"

    def _read(self) -> list[dict]:
        if not self.items_path.exists():
            return []
        data = json.loads(self.items_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{self.items_path} must hold a list")
        return data

    def _write(self, items: list[dict]) -> None:
        self.base.mkdir(parents=True, exist_ok=True)
        tmp = self.items_path.with_name(f".items.{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(items, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.items_path)

    def _log(self, event: str, item: dict, now: datetime, **extra) -> None:
        self.base.mkdir(parents=True, exist_ok=True)
        rec = {"ts": now.astimezone(timezone.utc).isoformat(), "event": event, "id": item["id"],
               "ticker": item["ticker"], **extra}
        with (self.base / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    def _save_image(self, item_id: str, image: dict) -> str:
        if not isinstance(image, dict):
            raise ValueError("image must be an object with type and data")
        data = str(image.get("data") or "")
        if "," in data[:100] and data.startswith("data:"):
            data = data.split(",", 1)[1]
        try:
            raw = base64.b64decode(data, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError("image data is not valid base64") from exc
        if not raw:
            raise ValueError("empty image")
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(f"image larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
        ext = _image_ext(str(image.get("type") or ""), raw)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        name = f"{item_id}_{uuid.uuid4().hex[:8]}{ext}"
        (self.images_dir / name).write_bytes(raw)
        return name

    def image_path(self, name: str) -> Path:
        if not IMAGE_NAME_RE.match(name or ""):
            raise ValueError("bad image name")
        path = self.images_dir / name
        if not path.exists():
            raise FileNotFoundError(name)
        return path

    # ---- reads ----
    def items(self) -> list[dict]:
        with self._lock:
            return self._read()

    # ---- writes ----
    def add(self, *, ticker: str, note: str = "", setup: str | None = None, level=None, level_dir: str | None = None,
            sessions: int | None = None, images: list | None = None, now: datetime, price: float | None = None) -> dict:
        t = normalize_ticker(ticker)
        note = str(note or "").strip()
        if len(note) > MAX_NOTE:
            raise ValueError(f"note longer than {MAX_NOTE} characters")
        setup = setup or suggest_setup(note) or "any"
        if setup not in SETUPS:
            raise ValueError(f"unknown setup: {setup}")
        lvl = _clean_level(level)
        if setup == "level" and lvl is None:
            raise ValueError("a price-level note needs a level")
        if lvl is not None:
            if level_dir not in (None, "", "above", "below"):
                raise ValueError("level_dir must be above or below")
            if not level_dir:
                if price is None:
                    raise ValueError("say whether to wait for price above or below the level")
                level_dir = "above" if lvl > price else "below"
        n = DEFAULT_SESSIONS if sessions in (None, "") else int(sessions)
        if not 1 <= n <= MAX_SESSIONS:
            raise ValueError(f"watch for 1 to {MAX_SESSIONS} sessions")
        images = list(images or [])
        if len(images) > MAX_IMAGES:
            raise ValueError(f"at most {MAX_IMAGES} images")
        start = session_of(now)
        item = {
            "id": uuid.uuid4().hex[:12], "ticker": t, "note": note, "setup": setup,
            "level": lvl, "level_dir": level_dir or None, "created_at": now.astimezone(timezone.utc).isoformat(),
            "created_session": start.isoformat(), "created_price": price,
            "expires_session": add_sessions(start, n).isoformat(), "status": "active", "images": [],
            "ready_first_at": None, "ready_first_session": None, "ready_last_session": None, "closed_at": None,
        }
        item["images"] = [self._save_image(item["id"], im) for im in images]
        with self._lock:
            items = self._read()
            items.append(item)
            self._write(items)
            self._log("created", item, now, setup=setup, note=note, level=lvl, price=price)
        return item

    def update(self, item_id: str, *, now: datetime, status: str | None = None, note: str | None = None,
               setup: str | None = None, extend: int | None = None, level=None, level_dir: str | None = None,
               images: list | None = None) -> dict:
        if not ITEM_ID_RE.match(item_id or ""):
            raise ValueError("bad item id")
        with self._lock:
            items = self._read()
            item = next((i for i in items if i["id"] == item_id), None)
            if item is None:
                raise KeyError(f"no watch note {item_id}")
            changes: dict = {}
            if status is not None:
                if status not in STATUSES:
                    raise ValueError(f"unknown status: {status}")
                changes["status"] = status
                item["closed_at"] = None if status == "active" else now.astimezone(timezone.utc).isoformat()
            if note is not None:
                if len(note) > MAX_NOTE:
                    raise ValueError(f"note longer than {MAX_NOTE} characters")
                changes["note"] = note.strip()
            if setup is not None:
                if setup not in SETUPS:
                    raise ValueError(f"unknown setup: {setup}")
                changes["setup"] = setup
            if level is not None or level_dir is not None:
                lvl = _clean_level(level) if level is not None else item.get("level")
                if level_dir not in (None, "above", "below"):
                    raise ValueError("level_dir must be above or below")
                changes["level"] = lvl
                changes["level_dir"] = level_dir or item.get("level_dir") or ("above" if lvl else None)
            if extend is not None:
                n = int(extend)
                if not 1 <= n <= MAX_SESSIONS:
                    raise ValueError(f"extend by 1 to {MAX_SESSIONS} sessions")
                base = max(date.fromisoformat(item["expires_session"]), session_of(now))
                changes["expires_session"] = add_sessions(base, n).isoformat()
                if item["status"] != "active" and status is None:
                    changes["status"] = "active"
                    item["closed_at"] = None
            if (changes.get("setup") or item["setup"]) == "level" and (changes.get("level", item.get("level")) is None):
                raise ValueError("a price-level note needs a level")
            new_images = list(images or [])
            if len(item["images"]) + len(new_images) > MAX_IMAGES:
                raise ValueError(f"at most {MAX_IMAGES} images")
            item.update(changes)
            item["images"] = item["images"] + [self._save_image(item_id, im) for im in new_images]
            self._write(items)
            self._log("updated", item, now, **{k: v for k, v in changes.items()}, images_added=len(new_images))
            return item

    def delete(self, item_id: str, *, now: datetime) -> None:
        if not ITEM_ID_RE.match(item_id or ""):
            raise ValueError("bad item id")
        with self._lock:
            items = self._read()
            item = next((i for i in items if i["id"] == item_id), None)
            if item is None:
                raise KeyError(f"no watch note {item_id}")
            self._write([i for i in items if i["id"] != item_id])
            for name in item.get("images") or []:
                if IMAGE_NAME_RE.match(name):
                    (self.images_dir / name).unlink(missing_ok=True)
            self._log("deleted", item, now)

    def mark_alert(self, item_id: str, session: date, now: datetime, *, provisional: bool, move: dict) -> bool:
        """Record a move alert. Logs once per session per note; True if this is the session's first."""
        with self._lock:
            items = self._read()
            item = next((i for i in items if i["id"] == item_id), None)
            if item is None or item.get("alert_last_session") == session.isoformat():
                return False
            item["alert_last_session"] = session.isoformat()
            item["alert_last_at"] = now.astimezone(timezone.utc).isoformat()
            item["alert_detail"] = move.get("why")
            item["alert_price"] = move.get("price")
            item["alert_count"] = int(item.get("alert_count") or 0) + 1
            self._write(items)
            self._log("alert", item, now, session=session.isoformat(), provisional=provisional, version=MOVE_VERSION,
                      detail=move.get("why"), price=move.get("price"), up_atr=move.get("up_atr"),
                      off_low_atr=move.get("off_low_atr"), rvol=move.get("rvol"), clv=move.get("clv"),
                      news=[n.get("headline") for n in move.get("news") or []], earnings=move.get("earnings"))
            return True

    def mark_ready(self, item_id: str, session: date, now: datetime, *, provisional: bool, detail: str) -> bool:
        """Record that a note's setup is live at ``session``. Logs once per session; True if anything changed."""
        with self._lock:
            items = self._read()
            item = next((i for i in items if i["id"] == item_id), None)
            if item is None or item.get("ready_last_session") == session.isoformat():
                return False
            if not item.get("ready_first_at"):
                item["ready_first_at"] = now.astimezone(timezone.utc).isoformat()
                item["ready_first_session"] = session.isoformat()
            item["ready_last_session"] = session.isoformat()
            self._write(items)
            self._log("ready", item, now, session=session.isoformat(), provisional=provisional, detail=detail)
            return True


def evaluate(item: dict, ev: dict | None, as_of: date) -> dict:
    """Where a note stands at ``as_of``. ``ev``: ``scan.evaluate_ticker`` output for the note's ticker.

    status: ready | setting_up | waiting | expired | closed | no_data
    """
    if item["status"] != "active":
        return {"status": "closed", "why": item["status"]}
    expired = as_of > date.fromisoformat(item["expires_session"])
    if ev is None:
        return {"status": "expired" if expired else "no_data", "why": "no daily bars for this ticker"}
    setup = item["setup"]
    piv, cont, kind = ev.get("pivot_state") or "", ev.get("cont_state") or "", ev.get("cont_kind") or ""
    ready = setting = False
    family = None
    why = ""
    if setup in ("reversal", "any") and piv in STATES_ACTIVE:
        ready, family, why = True, "pivot", f"swing-low reversal {piv}"
    elif setup in ("pullback", "any") and cont in STATES_ACTIVE and kind == "pullback":
        ready, family, why = True, "cont", f"pullback bounce {cont}"
    elif setup in ("breakout", "any") and cont in STATES_ACTIVE and kind == "breakout":
        ready, family, why = True, "cont", f"breakout {cont}"
    elif setup == "level" and item.get("level"):
        lvl, atr = float(item["level"]), ev.get("atr") or 0.0
        if item.get("level_dir") == "below":
            if ev["low"] <= lvl + LEVEL_BAND_ATR * atr:
                ready, why = True, f"traded down to {lvl:g} (low {ev['low']:.2f})"
            elif ev["close"] <= lvl + NEAR_LEVEL_ATR * atr:
                setting, why = True, f"{(ev['close'] - lvl) / atr:.1f} ATR above {lvl:g}" if atr else f"near {lvl:g}"
        else:
            if ev["close"] >= lvl - LEVEL_BAND_ATR * atr:
                ready, why = True, f"closed at/above {lvl:g} ({ev['close']:.2f})"
            elif ev["close"] >= lvl - NEAR_LEVEL_ATR * atr:
                setting, why = True, f"{(lvl - ev['close']) / atr:.1f} ATR below {lvl:g}" if atr else f"near {lvl:g}"
    if not ready and not setting:
        if setup in ("reversal", "any") and piv in ("setup", "pending"):
            setting, why = True, ("reversal bar printed, waiting for follow-through" if piv == "pending"
                                  else "stretched near its lows: no reversal bar yet")
        elif setup in ("pullback", "breakout", "any") and cont in ("setup", "pending"):
            setting, why = True, ("trend trigger printed, waiting for follow-through" if cont == "pending"
                                  else "uptrend pulling in / coiling: no trigger yet")
    if expired and not ready:
        return {"status": "expired", "why": f"watch window ended {item['expires_session']}"}
    status = "ready" if ready else "setting_up" if setting else "waiting"
    out = {"status": status, "why": why or "no matching setup yet", "family": family}
    if ready and family:
        out["plan"] = ev.get(f"{family}_plan")
    return out


def _fmt_pct(x: float) -> str:
    return f"{x:+.1%}".replace("-", "\u2212")


def move_check(item: dict, ev: dict | None, news: list[dict] | None, as_of: date, earnings: dict | None = None) -> dict | None:
    """Is a watched name starting to climb with volume or a catalyst behind it? ``news``: ``scan.news_since`` items
    (only ``catalyst`` ones count); ``earnings``: ``scan.earnings_since`` for the name. None when the check does
    not apply (closed or expired note, no bar, or a level note waiting for a DROP to its level)."""
    if item.get("status") != "active" or ev is None or as_of > date.fromisoformat(item["expires_session"]):
        return None
    if item.get("setup") == "level" and item.get("level_dir") == "below":
        return None
    close, prev, atr = ev.get("close"), ev.get("prev_close"), ev.get("atr")
    low, opn, clv, rvol = ev.get("low"), ev.get("open"), ev.get("clv"), ev.get("rvol")
    if not (close and prev and atr and atr > 0):
        return None
    up_atr = (close - prev) / atr
    off_low_atr = (close - low) / atr if low else 0.0
    holding = clv is not None and clv >= MOVE_MIN_CLV
    climbing = holding and (up_atr >= MOVE_UP_ATR or (off_low_atr >= MOVE_OFF_LOW_ATR and opn is not None and close > opn))
    vol_fuel = rvol is not None and rvol >= MOVE_RVOL
    news = [n for n in news or [] if n.get("catalyst")]
    cat_fuel = bool(news or earnings)
    active = bool(climbing and (vol_fuel or cat_fuel))
    parts = [f"{_fmt_pct(close / prev - 1)} ({up_atr:+.1f} ATR) from the prior close"]
    if off_low_atr >= MOVE_OFF_LOW_ATR and up_atr < MOVE_UP_ATR:
        parts.append(f"{off_low_atr:.1f} ATR off today's low")
    parts.append(f"volume {rvol:.1f}x normal for the time of day" if rvol is not None else "volume not readable yet")
    if earnings:
        parts.append(f"earnings out {earnings.get('known', '')[5:]} ET")
    if news:
        parts.append(f"{len(news)} catalyst headline{'s' if len(news) > 1 else ''} since the prior close")
    if ev.get("prior5_pct") is not None:
        parts.append(f"after {_fmt_pct(ev['prior5_pct'])} over the prior 5 sessions")
    fuel = " + ".join(x for x, on in (("volume", vol_fuel), ("earnings", bool(earnings)), ("news", bool(news))) if on) or None
    return {"active": active, "version": MOVE_VERSION, "why": "; ".join(parts), "fuel": fuel,
            "climbing": bool(climbing), "price": close, "up_atr": round(up_atr, 3), "off_low_atr": round(off_low_atr, 3),
            "rvol": rvol, "clv": clv, "news": news[:3], "earnings": earnings, "live": bool(ev.get("live_bar")),
            "session": as_of.isoformat()}
