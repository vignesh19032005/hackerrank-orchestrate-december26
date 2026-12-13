"""Split the budget: best passing option first, inside every cap."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from agent.db import Dataset, Request, Row
from agent.metrics import Candidate


@dataclass
class Terms:
    """Case-specific facts read from free text (filled by the interpreter)."""

    unit_value_by_ad: dict[str, float] = field(default_factory=dict)
    excluded: set[tuple[str, str]] = field(default_factory=set)
    exclusion_reasons: dict[str, str] = field(default_factory=dict)
    whole_booking_only: bool = False
    shared_cap_usd: float | None = None
    shared_cap_ads: set[str] = field(default_factory=set)
    min_outcomes: int = 0


@dataclass(frozen=True)
class Allocation:
    ad_id: str
    scope_id: str
    amount_usd: float


def current_limit(data: Dataset, candidate: Candidate, as_of: str) -> Row | None:
    """The newest ad-specific limit that was in force at the decision date."""
    rows = [r for r in data.limits(candidate.scope_id, as_of) if r["ad_id"] == candidate.ad_id]
    return rows[-1] if rows else None


def ad_cap_usd(limit: Row | None, candidate: Candidate) -> float:
    """Dollar cap from a spend limit and/or a remaining unit capacity."""
    if limit is None:
        return math.inf
    cap = math.inf if limit["max_spend_usd"] is None else float(limit["max_spend_usd"])
    if limit["remaining_capacity"] is not None:
        units = int(limit["remaining_capacity"])
        if units == 0:
            return 0.0
        if candidate.outcomes:
            cap = min(cap, units * candidate.spend_usd / candidate.outcomes)
    return cap


def unit_value(request: Request, terms: Terms, ad_id: str) -> tuple[float | None, float]:
    """Return (value per outcome, incentive still to subtract)."""
    if ad_id in terms.unit_value_by_ad:
        return terms.unit_value_by_ad[ad_id], request.incentive_cost_usd or 0.0
    return request.outcome_value_usd, request.incentive_cost_usd or 0.0


def priority(request: Request, terms: Terms, candidate: Candidate) -> float | None:
    """Higher is better. None means the option has no usable primary result."""
    if not candidate.outcomes or candidate.outcomes < terms.min_outcomes:
        return None
    if request.objective == "cost_per_outcome":
        return -candidate.spend_usd / candidate.outcomes
    if request.objective == "max_confirmed_outcomes":
        return float(candidate.outcomes)
    value, incentive = unit_value(request, terms, candidate.ad_id)
    net = candidate.net_value(value, incentive)
    if net is None or net <= 0 or not candidate.spend_usd:
        return None
    return net / candidate.spend_usd


def fundable(request: Request, terms: Terms, candidate: Candidate) -> bool:
    return (
        candidate.meets_limit(request) is True
        and (candidate.ad_id, candidate.scope_id) not in terms.excluded
        and priority(request, terms, candidate) is not None
    )


def _room(scope: Row, used: float) -> float:
    cap = scope["max_spend_usd"]
    return math.inf if cap is None else float(cap) - used


@dataclass(frozen=True)
class Booking:
    """A signed all-or-nothing block and what it is projected to deliver."""

    candidate: Candidate
    price_usd: float
    projected_outcomes: int
    projected_net_usd: float | None


def quote_booking(
    data: Dataset, request: Request, terms: Terms, candidate: Candidate
) -> Booking | None:
    """Price one complete block. None if it cannot legally be booked."""
    if not fundable(request, terms, candidate) or not candidate.spend_usd:
        return None
    limit = current_limit(data, candidate, request.as_of)
    affordable = min(request.budget_usd, _room(candidate.scope, 0.0))
    signed = limit is not None and limit["max_spend_usd"] is not None
    price = float(limit["max_spend_usd"]) if signed and limit is not None else affordable
    if price <= 0 or price > affordable + 1e-9:
        return None
    projected = math.floor(price * (candidate.outcomes or 0) / candidate.spend_usd + 1e-9)
    value, incentive = unit_value(request, terms, candidate.ad_id)
    net = None if value is None else round(projected * (value - incentive) - price, 2)
    return Booking(candidate, price, projected, net)


def best_booking(
    data: Dataset, request: Request, terms: Terms, options: list[Candidate]
) -> list[Allocation]:
    """Book at most one complete block, the best one for the client's objective."""
    quotes = [q for c in options if (q := quote_booking(data, request, terms, c))]
    if request.objective == "net_value":
        quotes = [q for q in quotes if q.projected_net_usd and q.projected_net_usd > 0]
        quotes.sort(key=lambda q: (-(q.projected_net_usd or 0), q.candidate.ad_id))
    elif request.objective == "max_confirmed_outcomes":
        quotes.sort(key=lambda q: (-q.projected_outcomes, q.price_usd, q.candidate.ad_id))
    else:
        quotes.sort(key=lambda q: (q.price_usd / max(q.projected_outcomes, 1), q.candidate.ad_id))
    if not quotes:
        return []
    top = quotes[0]
    return [Allocation(top.candidate.ad_id, top.candidate.scope_id, top.price_usd)]


def allocate(
    data: Dataset, request: Request, terms: Terms, options: list[Candidate]
) -> list[Allocation]:
    """Greedy fill. Scope caps and any shared cap are consumed across ads."""
    if terms.whole_booking_only:
        return best_booking(data, request, terms, options)
    ranked = sorted(
        (c for c in options if fundable(request, terms, c)),
        key=lambda c: (-(priority(request, terms, c) or 0.0), c.ad_id, c.scope_id),
    )
    budget = request.budget_usd
    shared = math.inf if terms.shared_cap_usd is None else terms.shared_cap_usd
    used_by_scope: dict[str, float] = {}
    plan: list[Allocation] = []
    for candidate in ranked:
        in_shared = candidate.ad_id in terms.shared_cap_ads
        amount = min(
            budget,
            _room(candidate.scope, used_by_scope.get(candidate.scope_id, 0.0)),
            ad_cap_usd(current_limit(data, candidate, request.as_of), candidate),
            shared if in_shared else math.inf,
        )
        amount = math.floor(amount * 100 + 1e-6) / 100
        if amount <= 0:
            continue
        plan.append(Allocation(candidate.ad_id, candidate.scope_id, amount))
        budget = round(budget - amount, 2)
        used_by_scope[candidate.scope_id] = used_by_scope.get(candidate.scope_id, 0.0) + amount
        if in_shared:
            shared -= amount
    return plan
