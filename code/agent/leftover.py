"""Why money stays unspent, and whether anything is really still waiting. Calculated by code."""

from __future__ import annotations

import re

from agent.allocate import Allocation, Terms, ad_cap_usd, current_limit, priority
from agent.db import Dataset, Request
from agent.metrics import PENDING, Candidate

_WAITING = re.compile(
    r"\b(pending|waiting|await\w*|not yet|"
    r"(more|further) (data|results|testing|performance)|"
    r"until\b[^.]{0,40}\b(settle\w*|confirm\w*|results?|reports?|data))\b",
    re.I,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def waiting_items(request: Request, options: list[Candidate]) -> list[str]:
    """Results that had not settled by the decision date."""
    items = []
    for option in options:
        if option.secondary_status == PENDING:
            items.append(f"{request.secondary_metric} for {option.ad_id} in {option.scope_id}")
        if option.outcome_status == PENDING:
            items.append(f"{request.success_event} for {option.ad_id} in {option.scope_id}")
    return items


def may_mention_waiting(waiting: list[str], source_texts: list[str]) -> bool:
    """True when a report is unsettled or the request's own records speak of waiting."""
    return bool(waiting) or any(_WAITING.search(text) for text in source_texts)


def claims_waiting(text: str) -> bool:
    return bool(_WAITING.search(text))


def without_waiting(text: str) -> str:
    """Drop the sentences that say something is still waiting."""
    kept = [s for s in _SENTENCE_END.split(text.strip()) if not claims_waiting(s)]
    return " ".join(kept)


def _blocker(
    data: Dataset, request: Request, terms: Terms, option: Candidate, funded_usd: float
) -> str:
    """The first hard rule that stops this ad from taking more money, if any."""
    name = option.ad_id
    if (option.ad_id, option.scope_id) in terms.excluded:
        return f"{name} does not meet the placement rule"
    passed = option.meets_limit(request)
    if passed is False:
        return f"{name} is over the {request.secondary_metric} limit"
    if passed is None:
        return f"{name} has no settled {request.secondary_metric}"
    if priority(request, terms, option) is None:
        if not option.outcomes or option.outcomes < terms.min_outcomes:
            return f"{name} has too few confirmed outcomes"
        return f"{name} does not earn more than it costs"
    approved = ad_cap_usd(current_limit(data, option, request.as_of), option)
    if funded_usd >= approved - 0.01:
        return f"{name} has reached its approved limit of ${funded_usd:g}"
    if option.ad_id in terms.shared_cap_ads and terms.shared_cap_usd is not None:
        return f"{name} is held by the shared cap of ${terms.shared_cap_usd:g}"
    return ""


def why_left(
    data: Dataset,
    request: Request,
    terms: Terms,
    options: list[Candidate],
    plan: list[Allocation],
) -> list[str]:
    """One plain reason per eligible market that cannot take the remaining budget."""
    if request.budget_usd - sum(a.amount_usd for a in plan) < 0.01:
        return []
    if terms.whole_booking_only:
        return ["only one complete signed block can be booked"]
    funded = {(a.ad_id, a.scope_id): a.amount_usd for a in plan}
    reasons = []
    for scope in data.scopes(request.case_id):
        if not scope["eligible"]:
            continue
        spent = sum(v for (_, scope_id), v in funded.items() if scope_id == scope["scope_id"])
        cap = scope["max_spend_usd"]
        if cap is not None and spent >= cap - 0.01:
            reasons.append(f"{scope['region']} is filled to its ${cap:g} cap")
            continue
        blockers = [
            _blocker(data, request, terms, o, funded.get((o.ad_id, o.scope_id), 0.0))
            for o in options
            if o.scope_id == scope["scope_id"]
        ]
        listed = ", ".join(b for b in blockers if b) or "no ad has usable history"
        reasons.append(f"{scope['region']}: {listed}")
    return reasons
