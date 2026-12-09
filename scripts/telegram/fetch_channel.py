"""Read-only Telegram channel history fetcher (Telethon, MTProto user API).

For callout-verification studies on channels whose public web preview is
disabled (content protection: t.me/s/<name> redirects and embeds say "Please
open Telegram to view this post"). The user API still returns message text to
a logged-in account, including for public channels the account has not joined.

Read-only by construction: resolves the channel and reads history/media; never
sends, joins, reacts, forwards or marks anything read.

Setup (once, in your own terminal; the login prompts for phone, code, 2FA):
    .venv/bin/pip install telethon==1.46.0
    # .env: TELEGRAM_API_ID=... TELEGRAM_API_HASH=...   (my.telegram.org -> API development tools)
    .venv/bin/python scripts/telegram/fetch_channel.py --login

Fetch (non-interactive after login):
    .venv/bin/python scripts/telegram/fetch_channel.py --channel primeoptionfreetrading \
        --out research/telegram_callouts_2026-12-02/raw --media

The session file is a full credential for the Telegram account. It lives in
Data/telegram/ (gitignored). Revoke it in Telegram -> Settings -> Devices when
the study is done.

Each fetch writes a new immutable snapshot `messages_<UTC stamp>.jsonl` (never
overwritten) plus a line in `fetch_runs.jsonl`. Diffing snapshots exposes posts
edited or deleted after the fact. Message ids in a channel are sequential, so
gaps between returned ids are deleted posts. Entity offsets are UTF-16 units
(Telegram's convention), not Python string indices.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SESSION = REPO / "Data" / "telegram" / "user.session"


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        raise ValueError(f"naive datetime from Telegram: {dt!r}")
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _kind(obj: Any, prefix: str) -> str | None:
    return None if obj is None else type(obj).__name__.removeprefix(prefix)


def message_record(msg: Any) -> dict:
    """Flatten one Telethon Message/MessageService into a JSON-safe dict."""
    media = getattr(msg, "media", None)
    doc = getattr(media, "document", None)
    fwd = getattr(msg, "fwd_from", None)
    reply_to = getattr(msg, "reply_to", None)
    replies = getattr(msg, "replies", None)
    reactions = getattr(msg, "reactions", None)
    action = getattr(msg, "action", None)
    return {
        "id": msg.id,
        "date_utc": _iso(msg.date),
        "edit_date_utc": _iso(getattr(msg, "edit_date", None)),
        "service_action": _kind(action, "MessageAction"),
        "text": getattr(msg, "message", None) or "",
        "entities": [
            {"type": _kind(e, "MessageEntity"), "offset": e.offset, "length": e.length,
             "url": getattr(e, "url", None)}
            for e in (getattr(msg, "entities", None) or [])
        ],
        "media_type": _kind(media, "MessageMedia"),
        "mime_type": getattr(doc, "mime_type", None),
        "grouped_id": getattr(msg, "grouped_id", None),
        "reply_to_msg_id": getattr(reply_to, "reply_to_msg_id", None),
        "views": getattr(msg, "views", None),
        "forwards": getattr(msg, "forwards", None),
        "replies": getattr(replies, "replies", None),
        "reactions": [
            {"reaction": getattr(r.reaction, "emoticon", None) or _kind(r.reaction, "Reaction"),
             "count": r.count}
            for r in (getattr(reactions, "results", None) or [])
        ],
        "post_author": getattr(msg, "post_author", None),
        "pinned": bool(getattr(msg, "pinned", False)),
        "fwd_from": None if fwd is None else {
            "date_utc": _iso(getattr(fwd, "date", None)),
            "from_name": getattr(fwd, "from_name", None),
            "from_channel_id": getattr(getattr(fwd, "from_id", None), "channel_id", None),
            "channel_post": getattr(fwd, "channel_post", None),
        },
    }


def is_image(rec: dict) -> bool:
    return rec["media_type"] == "Photo" or (rec["mime_type"] or "").startswith("image/")


def make_client(session: Path):
    from dotenv import load_dotenv
    from telethon import TelegramClient

    load_dotenv(REPO / ".env")
    api_id, api_hash = os.environ.get("TELEGRAM_API_ID"), os.environ.get("TELEGRAM_API_HASH")
    if not api_id or not api_hash:
        raise SystemExit("Set TELEGRAM_API_ID and TELEGRAM_API_HASH in .env "
                         "(my.telegram.org -> API development tools).")
    session.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return TelegramClient(str(session), int(api_id), api_hash, flood_sleep_threshold=300)


async def login(session: Path) -> None:
    client = make_client(session)
    await client.start()  # interactive: phone, code, 2FA password
    me = await client.get_me()
    await client.disconnect()
    for p in session.parent.glob(session.stem + ".session*"):
        p.chmod(0o600)
    print(f"Logged in (user id {me.id}). Session saved to {session}.")


async def fetch(session: Path, channel: str, out_dir: Path, media: bool) -> None:
    import telethon
    from telethon.tl.functions.channels import GetFullChannelRequest

    client = make_client(session)
    await client.connect()
    try:
        if not await client.is_user_authorized():
            raise SystemExit("Not logged in. Run `.venv/bin/python scripts/telegram/fetch_channel.py "
                             "--login` in your own terminal first.")
        entity = await client.get_entity(channel)
        full = await client(GetFullChannelRequest(entity))
        out_dir.mkdir(parents=True, exist_ok=True)
        media_dir = out_dir / "media"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snap = out_dir / f"messages_{stamp}.jsonl"
        ids: list[int] = []
        media_errors = 0
        with snap.open("x", encoding="utf-8") as fh:  # "x": never overwrite a raw snapshot
            async for msg in client.iter_messages(entity, reverse=True):
                rec = message_record(msg)
                if media and is_image(rec):
                    media_dir.mkdir(exist_ok=True)
                    existing = list(media_dir.glob(f"{msg.id}.*"))
                    if existing:
                        rec["media_file"] = existing[0].name
                    else:
                        try:
                            path = await client.download_media(msg, file=str(media_dir / str(msg.id)))
                            rec["media_file"] = Path(path).name if path else None
                        except Exception as exc:  # recorded, not fatal: text is the primary record
                            rec["media_error"] = repr(exc)
                            media_errors += 1
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ids.append(msg.id)
        run = {
            "fetched_at_utc": stamp, "snapshot": snap.name, "channel": channel,
            "channel_id": entity.id, "title": entity.title,
            "noforwards": bool(getattr(entity, "noforwards", False)),
            "participants_count": full.full_chat.participants_count,
            "messages": len(ids), "min_id": min(ids, default=None), "max_id": max(ids, default=None),
            "id_gaps": (max(ids) - min(ids) + 1 - len(ids)) if ids else None,
            "media_errors": media_errors, "telethon": telethon.__version__,
        }
        with (out_dir / "fetch_runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(run) + "\n")
        print(json.dumps(run, indent=2))
    finally:
        await client.disconnect()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--login", action="store_true", help="interactive one-time login (run in your terminal)")
    ap.add_argument("--channel", help="public username, e.g. primeoptionfreetrading")
    ap.add_argument("--out", type=Path, help="raw output directory")
    ap.add_argument("--media", action="store_true", help="also download images (callout screenshots)")
    ap.add_argument("--session", type=Path, default=DEFAULT_SESSION)
    a = ap.parse_args()
    if a.login:
        asyncio.run(login(a.session))
    elif a.channel and a.out:
        asyncio.run(fetch(a.session, a.channel, a.out, a.media))
    else:
        ap.error("use --login, or --channel and --out")


if __name__ == "__main__":
    main()
