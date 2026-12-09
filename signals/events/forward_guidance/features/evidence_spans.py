"""Locate proposed evidence in the original, HTML-decoded filing text."""

from __future__ import annotations

import re


def locate_quote(source: str, quote: str) -> list[tuple[int, int]]:
    """Return exact offsets, accepting whitespace variation and preserving source text."""
    if not quote or not quote.strip():
        return []
    pattern = r"\s+".join(re.escape(word) for word in quote.split())
    return [(match.start(), match.end()) for match in re.finditer(pattern, source)]
