"""Extract reasons management explicitly links to guidance in a release."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape


REASONS = {
    "demand": r"demand|bookings|(?:order|sales|market) volumes?|new orders|customer spending|sell[- ]through|competition",
    "currency": r"foreign exchange|FX|currency|exchange rates?",
    "cost_margin": r"costs?|inflation|margin(?:s| pressure)?|input prices?|freight|discounting|pricing",
    "financing": r"financ(?:ing|ial leverage)|interest expense|debt(?: levels?)?|capital expenditures?|capex|liquidity",
    "restructuring": r"restructur\w*|severance|impairments?|write[- ]downs?|litigation|settlements?|charges?",
    "timing": r"timing|delayed?|delay(?:s|ed)?|pull[- ]forward|shipment shifts?|defer(?:red|ral)?",
    "policy": r"tariffs?|regulat\w*|tax(?:es| rates?| law| credits?)?|government policy",
    "transactions": r"acquisitions?|divestitures?|mergers?|(?:asset|business) sales?",
}
REASON_RULES = {name: re.compile(rf"\b(?:{terms})\b", re.I) for name, terms in REASONS.items()}
TEMPORARY = re.compile(r"\b(?:one[- ]time|non[- ]recurring|temporary|short[- ]lived|transitory|only this quarter)\b", re.I)
PERSISTENT = re.compile(r"\b(?:persistent|structural|ongoing|multi[- ]year|continuing through|for the remainder of)\b", re.I)
GUIDANCE = re.compile(r"\b(?:guidance|outlook|forecasts?|financial targets?|EPS targets?|revenue targets?)\b", re.I)
ATTRIBUTION = re.compile(
    r"\b(?:because of|because|due (?:in part )?to|as a result of|driven (?:in part )?by|"
    r"attributable to|reflect(?:s|ing)?|in response to|primarily from)\b", re.I,
)
DIRECTION_RULES = {
    "raised": re.compile(r"\b(?:rais(?:e[sd]?|ing)|increas(?:e[sd]?|ing)|lift(?:s|ed|ing)?)\b", re.I),
    "lowered": re.compile(r"\b(?:lower(?:s|ed|ing)?|reduc(?:e[sd]?|ing)|cut(?:s|ting)?)\b", re.I),
    "withdrawn": re.compile(r"\b(?:withdraw(?:s|n|ing)?|withdrew|suspend(?:s|ed|ing)?)\b", re.I),
    "reaffirmed": re.compile(r"\b(?:reaffirm(?:s|ed|ing)?|reiterat(?:e[sd]?|ing)|maintain(?:s|ed|ing)?)\b", re.I),
}
BOILERPLATE = re.compile(
    r"\b(?:forward[- ]looking statements and|this (?:press )?release contains|"
    r"about (?:this press release|forward[- ]looking statements)|cautionary statement regarding)\b", re.I,
)
SENTENCES = re.compile(r"[\n;•]+|(?<![A-Z]\.[A-Z]\.)(?<=[.!?])\s+(?=[A-Z“\"'])")
UNCERTAIN = re.compile(r"\b(?:if|unless|previously|may|might|could|would|had|did not|has not)\b", re.I)
COMPARISON = re.compile(r"\b(?:above|below|consistent with|in line with|versus|compared (?:to|with))\b", re.I)
FORWARD_DECISION = re.compile(r"\b(?:expect\w*|revis\w*|updat\w*|project\w*)\b", re.I)
MORE_EVIDENCE = re.compile(r"\s*(?:,\s*|\s+)(?:and|while|as well as)\s+", re.I)


@dataclass(frozen=True)
class ManagementReason:
    reason: str
    duration: str
    direction: str
    passage: str


def management_reasons(text: str) -> list[ManagementReason]:
    """Retain explicit causal language. Duration is unknown unless management states it."""
    evidence: list[ManagementReason] = []
    seen: set[ManagementReason] = set()
    body = BOILERPLATE.split(unescape(text), maxsplit=1)[0]
    for chunk in SENTENCES.split(body):
        sentence = " ".join(chunk.split())
        for reference in GUIDANCE.finditer(sentence):
            clause = sentence[max(0, reference.start() - 135):reference.end()]
            linked = sentence[reference.end():reference.end() + 440]
            match = ATTRIBUTION.search(linked, 0, min(95, len(linked)))
            if match is None or UNCERTAIN.search(clause):
                continue
            # A separate action between 'guidance' and the connector can describe a different event.
            bridge = linked[:match.start()]
            if re.search(r"[.!?;:]|\b(?:and we|and the company|but)\b", bridge, re.I):
                continue
            statement = clause + bridge
            if re.search(r"\b(?:excludes?|does not|doesn't|did not|didn't)\b", statement, re.I):
                continue
            directions = [direction for direction, pattern in DIRECTION_RULES.items() if pattern.search(statement)]
            if COMPARISON.search(clause) and not directions and not FORWARD_DECISION.search(statement):
                continue
            direction = directions[0] if len(directions) == 1 else "unspecified"
            passage = sentence[max(0, reference.start() - 110):reference.end() + 350]
            for factor in MORE_EVIDENCE.split(linked[match.end():]):
                temporary, persistent = bool(TEMPORARY.search(factor)), bool(PERSISTENT.search(factor))
                duration = "temporary" if temporary and not persistent else "persistent" if persistent and not temporary else "unstated"
                reasons = [name for name, rule in REASON_RULES.items() if rule.search(factor)] or ["other"]
                for reason in reasons:
                    item = ManagementReason(reason, duration, direction, passage)
                    if item not in seen:
                        seen.add(item)
                        evidence.append(item)
    return evidence


REASON_FEATURES = (
    "reason_present", "reason_temporary", "reason_persistent", "reason_unstated",
    "reason_cut_temporary", "reason_cut_persistent", "reason_raise_temporary", "reason_raise_persistent",
    *(f"reason_{reason}" for reason in REASONS),
)


def reason_features(evidence: list[ManagementReason]) -> dict[str, int]:
    flags = {f"reason_{item.reason}" for item in evidence}
    flags.update(f"reason_{item.duration}" for item in evidence)
    for item in evidence:
        if item.duration in {"temporary", "persistent"} and item.direction in {"lowered", "raised"}:
            action = "cut" if item.direction == "lowered" else "raise"
            flags.add(f"reason_{action}_{item.duration}")
    if evidence:
        flags.add("reason_present")
    return {name: int(name in flags) for name in REASON_FEATURES}
