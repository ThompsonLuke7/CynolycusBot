from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest

from scripts.telegram.fetch_channel import is_image, message_record


class MessageMediaPhoto:  # class names matter: media_type is derived from them
    pass


class MessageMediaDocument:
    def __init__(self, mime: str) -> None:
        self.document = NS(mime_type=mime)


class MessageEntityBold(NS):
    pass


class ReactionEmoji(NS):
    pass


class MessageActionPinMessage:
    pass


UTC = timezone.utc


def msg(**kw) -> NS:
    base = dict(id=7, date=datetime(2026, 8, 14, 19, 29, tzinfo=UTC), edit_date=None, message="SPY 600C",
                entities=None, media=None, fwd_from=None, reply_to=None, replies=None, reactions=None,
                grouped_id=None, views=33, forwards=0, post_author=None, pinned=False)
    base.update(kw)
    return NS(**base)


def test_text_post_flattens_with_utc_times() -> None:
    est = timezone(timedelta(hours=-5))
    r = message_record(msg(edit_date=datetime(2026, 8, 14, 15, 40, tzinfo=est),
                           entities=[MessageEntityBold(offset=0, length=3)],
                           reactions=NS(results=[NS(reaction=ReactionEmoji(emoticon="🔥"), count=3)])))
    assert r["date_utc"] == "2026-08-14T19:29:00Z"
    assert r["edit_date_utc"] == "2026-08-14T20:40:00Z"
    assert r["text"] == "SPY 600C" and r["service_action"] is None
    assert r["entities"] == [{"type": "Bold", "offset": 0, "length": 3, "url": None}]
    assert r["reactions"] == [{"reaction": "🔥", "count": 3}]
    assert r["media_type"] is None and not is_image(r)


def test_photo_and_image_document_are_images() -> None:
    assert is_image(message_record(msg(media=MessageMediaPhoto())))
    r = message_record(msg(media=MessageMediaDocument("image/png")))
    assert r["media_type"] == "Document" and r["mime_type"] == "image/png" and is_image(r)
    assert not is_image(message_record(msg(media=MessageMediaDocument("video/mp4"))))


def test_service_message_and_forward() -> None:
    svc = NS(id=2, date=datetime(2026, 8, 14, tzinfo=UTC), action=MessageActionPinMessage())
    r = message_record(svc)
    assert r["service_action"] == "PinMessage" and r["text"] == ""
    fwd = NS(date=datetime(2026, 8, 1, tzinfo=UTC), from_name=None, from_id=NS(channel_id=99), channel_post=5)
    r = message_record(msg(fwd_from=fwd))
    assert r["fwd_from"] == {"date_utc": "2026-08-01T00:00:00Z", "from_name": None,
                             "from_channel_id": 99, "channel_post": 5}


def test_naive_datetime_fails_fast() -> None:
    with pytest.raises(ValueError):
        message_record(msg(date=datetime(2026, 8, 14, 19, 29)))
