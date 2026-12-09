"""Auditable research baseline for explicit management guidance revisions."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from html import unescape


REVISION = {
    "raised": r"rais(?:e[sd]?|ing)|increas(?:e[sd]?|ing)",
    "lowered": r"lower(?:s|ed|ing)?|reduc(?:e[sd]?|ing)|cut(?:s|ting)?",
    "reaffirmed": r"reaffirm(?:s|ed|ing)?|reiterat(?:e[sd]?|ing)|maintain(?:s|ed|ing)?",
    "withdrawn": r"withdraw(?:s|n|ing)?|withdrew|suspend(?:s|ed|ing)?",
}
METRIC = r"(?:non[- ]GAAP |GAAP |adjusted )?(?:(?:total |net )?revenues?|sales|EPS|earnings per share|margins?|cash flow|billings|ARR)"
TARGET = rf"(?:guidance|outlook|forecast|targets?|{METRIC})"
PERIOD = r"(?:annual|full[- ]year|fiscal year|fiscal \d{4}|FY\s*\d{2,4}|(?:next|first|second|third|fourth) quarter|Q[1-4])"
# Require a direct grammatical link and either a guidance noun or a forward-period target.
OBJECT = (
    rf"(?:(?:our|its|the|prior|previous|company(?:'s|’s))\s+){{0,3}}"
    rf"(?:(?:{PERIOD}|\d{{4}})\s+){{0,3}}"
    rf"(?:(?:financial\s+)?(?:guidance|outlook|forecast)|(?:{METRIC})(?:\s+and\s+{METRIC})?\s+(?:guidance|outlook|forecast|targets?))"
)
RULES = {
    label: re.compile(
        rf"\b(?:{verb})\s+{OBJECT}\b|\b{TARGET}\s+(?:was|were|is|has been|have been)\s+(?:{verb})\b",
        re.I,
    )
    for label, verb in REVISION.items()
}
HISTORICAL_OR_CONDITIONAL = re.compile(
    r"\b(?:had|previously|already|not|never|may|might|could|would|should|will|to)\s+(?:have\s+|been\s+)*$",
    re.I,
)
ANNUAL = re.compile(r"\b(?:annual|full[- ]year|fiscal year|FY\s*\d{2,4})\b", re.I)
QUARTER = re.compile(r"\b(?:next quarter|(?:first|second|third|fourth) quarter|Q[1-4])\b", re.I)
ANNUAL_START = re.compile(r"\bfor (?:fiscal (?:year )?)?(20\d{2}),\s+", re.I)
NUMBER = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
REVENUE_RANGE = re.compile(
    rf"(?:expects?|forecasts?) (?:total |net )?revenue to be (?:in the range of )?"
    rf"\${NUMBER} (billion|million)\s*(?:to|[–-])\s*\${NUMBER} (billion|million)", re.I,
)
EPS_RANGE = re.compile(
    rf"\b(?:(non[- ]GAAP|GAAP|adjusted) )?(?:diluted )?(?:earnings per share|EPS)"
    rf" (?:is|are) (?:now )?expected to be (?:in the range of )?"
    rf"\${NUMBER}\s*(?:to|[–-])\s*\${NUMBER} for (?:the |full[- ]|fiscal )*year\b", re.I,
)


@dataclass(frozen=True)
class GuidanceEvidence:
    direction: str
    period: str
    passage: str


@dataclass(frozen=True)
class AnnualRange:
    fiscal_year: int
    metric: str
    basis: str
    low: float
    high: float


def classify_range_revision(old_low: float, old_high: float, new_low: float, new_high: float) -> str:
    """Describe the change in range endpoints without assuming economic desirability."""
    if old_low > old_high or new_low > new_high:
        raise ValueError("Guidance ranges must have ordered endpoints")
    if new_low == old_low and new_high == old_high:
        return "unchanged"
    if new_low >= old_low and new_high >= old_high:
        return "raised"
    if new_low <= old_low and new_high <= old_high:
        return "lowered"
    if new_low > old_low and new_high < old_high:
        return "narrowed"
    return "widened"


def classify_guidance(text: str) -> tuple[str, list[GuidanceEvidence]]:
    """Return explicit revisions and source passages. No match means direction is unknown."""
    evidence: list[GuidanceEvidence] = []
    for chunk in re.split(r"[\n;•]+|(?<=[.!?])\s+", unescape(text)):
        clause = " ".join(chunk.split())
        for direction, pattern in RULES.items():
            for match in pattern.finditer(clause):
                prefix = clause[:match.start()]
                if HISTORICAL_OR_CONDITIONAL.search(prefix) or re.search(r"\b(?:if|unless)\b", prefix, re.I):
                    continue
                passage = clause[max(0, match.start() - 45):match.end() + 55]
                suffix = re.match(rf"\s+for\s+(?:the\s+)?{PERIOD}\b", clause[match.end():], re.I)
                target = match[0] + (suffix[0] if suffix else "")
                period = "quarter" if QUARTER.search(target) else "full_year" if ANNUAL.search(target) else "unspecified"
                evidence.append(GuidanceEvidence(direction, period, passage))
    directions = {item.direction for item in evidence}
    if len(directions) > 1:
        return "mixed", evidence
    return next(iter(directions), "no_revision_detected"), evidence


def annual_ranges(text: str) -> list[AnnualRange]:
    """Read explicit dollar ranges in annual outlook prose in issuer-reported currency."""
    prose = unescape(text)
    found: set[AnnualRange] = set()
    for period in ANNUAL_START.finditer(prose):
        year = int(period[1])
        block = " ".join(prose[period.end():period.end() + 650].split())
        first, *rest = re.split(r"(?<=[.!?])\s+", block, maxsplit=2)
        revenue = REVENUE_RANGE.search(first)
        if revenue:
            low, low_unit, high, high_unit = revenue.groups()
            low_value = float(low.replace(",", "")) * (1000 if low_unit.lower() == "billion" else 1)
            high_value = float(high.replace(",", "")) * (1000 if high_unit.lower() == "billion" else 1)
            if 0 < low_value <= high_value:
                found.add(AnnualRange(year, "revenue_millions", "reported", low_value, high_value))
        earnings = EPS_RANGE.search(f"{first} {rest[0] if rest else ''}")
        if earnings:
            basis, low, high = earnings.groups()
            low_value, high_value = float(low.replace(",", "")), float(high.replace(",", ""))
            if 0 < low_value <= high_value:
                found.add(AnnualRange(year, "eps", basis.lower().replace(" ", "-") if basis else "unspecified",
                                      low_value, high_value))
    return sorted(found, key=lambda r: (r.fiscal_year, r.metric, r.basis, r.low, r.high))


def compare_annual_ranges(current: list[AnnualRange], previous: list[AnnualRange]) -> list[dict]:
    """Compare unique, same-year, same-basis ranges and retain both sets of bounds."""
    def key(r: AnnualRange) -> tuple[int, str, str]:
        return r.fiscal_year, r.metric, r.basis

    revisions = []
    for item in current:
        before = [r for r in previous if key(r) == key(item)]
        if len(before) != 1 or sum(key(r) == key(item) for r in current) != 1:
            continue
        old = before[0]
        revisions.append({**asdict(item), "prior_low": old.low, "prior_high": old.high,
                          "range_revision": classify_range_revision(old.low, old.high, item.low, item.high),
                          "midpoint_change_pct": round(100 * ((item.low + item.high) / (old.low + old.high) - 1), 6)})
    return revisions
