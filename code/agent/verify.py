"""Independent checks on a finished plan and on the model's words."""

from __future__ import annotations

import re
from typing import Any

from agent.allocate import Allocation, Terms
from agent.db import Dataset, Request
from agent.leftover import claims_waiting
from agent.metrics import Candidate

MIN_RATIONALE_CHARS = 60
_AD_ID = re.compile(r"\bad_\d+\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_RECORD_ID = re.compile(r"\b[a-z][a-z-]*_\d+\b|\b(?:ad|scope|delivery) \d+\b", re.I)
_MONEY_OR_RATE = re.compile(r"\$\s?\d[\d.]*|\d+(?:\.\d+)?\s?%")
SMALL_COUNT = 12


def plan_problems(
    data: Dataset,
    request: Request,
    terms: Terms,
    options: list[Candidate],
    plan: list[Allocation],
) -> list[str]:
    """Re-check every funded line against the hard rules."""
    problems = []
    by_key = {(c.ad_id, c.scope_id): c for c in options}
    scopes = {s["scope_id"]: s for s in data.scopes(request.case_id)}
    spent: dict[str, float] = {}
    for line in plan:
        option = by_key.get((line.ad_id, line.scope_id))
        if option is None or not scopes[line.scope_id]["eligible"]:
            problems.append(f"{line.ad_id} in {line.scope_id} is not an eligible option")
            continue
        if option.meets_limit(request) is not True:
            problems.append(f"{line.ad_id} has not passed the secondary limit")
        if (line.ad_id, line.scope_id) in terms.excluded:
            problems.append(f"{line.ad_id} is excluded by a placement rule")
        spent[line.scope_id] = spent.get(line.scope_id, 0.0) + line.amount_usd
    for scope_id, amount in spent.items():
        cap = scopes[scope_id]["max_spend_usd"]
        if cap is not None and amount > cap + 0.005:
            problems.append(f"{scope_id} exceeds its cap of {cap}")
    if sum(line.amount_usd for line in plan) > request.budget_usd + 0.005:
        problems.append("allocations exceed the budget")
    return problems


def _numbers(text: str) -> list[float]:
    """Every number in the text, ignoring the digits inside record IDs."""
    return [float(x) for x in _NUMBER.findall(_RECORD_ID.sub(" ", text.replace(",", "")))]


def _figures_to_check(text: str) -> list[float]:
    """Every money amount and percentage, plus other numbers too large to be a simple count."""
    plain = text.replace(",", "")
    priced = [x for match in _MONEY_OR_RATE.findall(plain) for x in _numbers(match)]
    others = _numbers(_MONEY_OR_RATE.sub(" ", plain))
    return priced + [n for n in others if not (n.is_integer() and n <= SMALL_COUNT)]


def _supported(figure: float, stated: list[float]) -> bool:
    return any(abs(figure - s) < 0.011 or figure in (round(s, 1), round(s)) for s in stated)


def text_problems(
    rationale: str, facts: str, known_ads: set[str], may_wait: bool = True
) -> list[str]:
    """Catch blank text, unknown ads, invented figures and invented waiting."""
    problems = []
    if len(rationale.strip()) < MIN_RATIONALE_CHARS:
        problems.append("the rationale is too short to explain the decision")
    unknown = sorted(set(_AD_ID.findall(rationale)) - known_ads)
    if unknown:
        problems.append(f"these ads are not part of this case: {', '.join(unknown)}")
    stated = _numbers(facts)
    invented = [f for f in _figures_to_check(rationale) if not _supported(f, stated)]
    if invented:
        problems.append(f"these figures are not in the evidence: {invented}")
    if not may_wait and claims_waiting(rationale):
        problems.append(
            "nothing is pending or waiting in this case: give the calculated reason instead"
        )
    return problems


def filtered_sources(items: list[dict[str, Any]], known: set[str]) -> list[dict[str, Any]]:
    """Drop recommendations that cite a source nobody read."""
    return [i for i in items if not i.get("source_id") or i["source_id"] in known]
