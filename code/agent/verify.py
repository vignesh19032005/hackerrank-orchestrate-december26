"""Independent checks on a finished plan and on the model's words."""

from __future__ import annotations

import re
from typing import Any

from agent.allocate import Allocation, Terms
from agent.db import Dataset, Request
from agent.metrics import Candidate

MIN_RATIONALE_CHARS = 60
_AD_ID = re.compile(r"\bad_\d+\b")
_FIGURE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)|(\d+(?:\.\d+)?)\s?%")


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


def _figures(text: str) -> set[float]:
    return {float((a or b).replace(",", "")) for a, b in _FIGURE.findall(text)}


def text_problems(rationale: str, facts: str, known_ads: set[str]) -> list[str]:
    """Catch blank text, unknown ads and figures that are not in the evidence."""
    problems = []
    if len(rationale.strip()) < MIN_RATIONALE_CHARS:
        problems.append("the rationale is too short to explain the decision")
    unknown = sorted(set(_AD_ID.findall(rationale)) - known_ads)
    if unknown:
        problems.append(f"these ads are not part of this case: {', '.join(unknown)}")
    stated = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", facts.replace(",", ""))]
    invented = [f for f in _figures(rationale) if not any(abs(f - s) < 0.011 for s in stated)]
    if invented:
        problems.append(f"these figures are not in the evidence: {invented}")
    return problems


def filtered_sources(items: list[dict[str, Any]], known: set[str]) -> list[dict[str, Any]]:
    """Drop recommendations that cite a source nobody read."""
    return [i for i in items if not i.get("source_id") or i["source_id"] in known]
