"""Warnings that keep a reader from trusting a number too far. All decided by code."""

from __future__ import annotations

import re

from agent.allocate import Allocation, Terms
from agent.db import Request
from agent.metrics import Candidate

UNFAIR = "Not a fair comparison"
_LABEL = re.compile(r"delivery\b|scope recorded", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_BUTTON_CHANGE = re.compile(r"\b(cta|button|call to action)\b[^.]{0,20}\bchanged\b", re.I)
_OTHER_CHANGE = re.compile(r"\b(language|copy|caption|image|video|headline)\b", re.I)
_PREAMBLE = re.compile(r"^.*?\b(because|as)\b\s+", re.I)
MAX_REASON_CHARS = 90
REASON_ROOM_CHARS = 360
NOTE_ROOM_CHARS = 260
_DETAIL = re.compile(r"\s*\([^)]*\)|,? which\b.*$|; .*$")


def break_reason(notes: list[str]) -> str:
    """The first sentence of the assignment notes that says more than which batch it is."""
    for note in notes:
        for sentence in _SENTENCE_END.split(note.strip()):
            if not _LABEL.search(sentence):
                return sentence
    return "part of one group was delivered outside the assigned audience."


def several_changes(changed_element: str) -> bool:
    """True when the record says the button changed along with something else."""
    return bool(_BUTTON_CHANGE.search(changed_element) and _OTHER_CHANGE.search(changed_element))


def unfair_sentence(comparisons: list[dict[str, object]]) -> str:
    broken = [
        str(c["comparison_id"]) for c in comparisons if str(c.get("finding", "")).startswith(UNFAIR)
    ]
    if not broken:
        return ""
    return f"Test {', '.join(broken)} is not a fair comparison."


def _short_reason(reason: str) -> str:
    first = _SENTENCE_END.split(reason.strip())[0]
    first = _PREAMBLE.sub("", first) if " fail" in first.lower() else first
    first = _DETAIL.sub("", first)
    if len(first) > MAX_REASON_CHARS:
        first = first[:MAX_REASON_CHARS].rsplit(" ", 1)[0]
    return first.rstrip(" .,;")


def rejected_sentence(
    request: Request, options: list[Candidate], plan: list[Allocation], terms: Terms
) -> str:
    """Why the best-selling ad that passes the limit, and is funded nowhere, cannot be used."""
    funded = {a.ad_id for a in plan}
    ruled_out = [
        o
        for o in options
        if o.ad_id in terms.exclusion_reasons
        and o.ad_id not in funded
        and o.meets_limit(request) is not False
    ]
    if not ruled_out:
        return ""
    best = max(ruled_out, key=lambda o: (o.outcomes or 0, o.ad_id))
    reason = _short_reason(terms.exclusion_reasons[best.ad_id])
    return f"Placement rule on {best.ad_id}: {reason}." if reason else ""


def fragile_sentence(request: Request, options: list[Candidate], plan: list[Allocation]) -> str:
    """Say when a single further result would take a funded ad past the limit."""
    funded = {(a.ad_id, a.scope_id) for a in plan}
    at_most = request.secondary_operator == "<="
    for option in options:
        count, total = option.numerator, option.denominator
        if (option.ad_id, option.scope_id) not in funded or count is None or not total:
            continue
        rate = 100 * (count + (1 if at_most else -1)) / total
        limit = request.secondary_limit_pct
        holds = rate <= limit + 1e-9 if at_most else rate >= limit - 1e-9
        if option.meets_limit(request) and not holds:
            return f"Thin margin: one more failure would put {option.ad_id} past the limit."
    return ""


def runner_up_sentence(
    request: Request,
    options: list[Candidate],
    plan: list[Allocation],
    terms: Terms,
    text: str,
) -> str:
    """The closest passing alternative, unless the explanation already names it."""
    if request.objective != "cost_per_outcome" or not plan:
        return ""
    funded = {a.ad_id for a in plan}
    others = [
        (cost, o.ad_id)
        for o in options
        if o.ad_id not in funded
        and o.ad_id not in terms.exclusion_reasons
        and o.meets_limit(request)
        and (cost := o.cost_per_outcome()) is not None
    ]
    if not others:
        return ""
    cost, ad_id = min(others)
    if ad_id in text.lower():
        return ""
    return f"Next best passing option: {ad_id} at ${cost:g} per outcome."


def with_extras(text: str, extras: list[str], room: int) -> str:
    """Add each helpful but optional sentence only while the explanation stays short."""
    for extra in extras:
        if extra and len(text) + len(extra) + 1 <= room:
            text = f"{text} {extra}"
    return text
