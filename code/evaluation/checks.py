"""Deterministic checks of one output row against the dataset.

The checks read the database directly and do not call the allocator, so a
mistake in the allocator cannot hide itself.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agent.db import Dataset, Request
from agent.metrics import Candidate, candidates
from evaluation.claims import claim_problems

Row = dict[str, str]

JSON_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)
_AD_ID = re.compile(r"\bad_\d+\b")
_CENT = 0.005


def parse_row(row: Row) -> tuple[dict[str, list[Any]], list[str]]:
    """Decode every JSON cell. Each must hold an array of objects."""
    parsed: dict[str, list[Any]] = {}
    problems = []
    for column in JSON_COLUMNS:
        try:
            value = json.loads(row[column])
        except (json.JSONDecodeError, KeyError):
            value = None
        if not isinstance(value, list) or not all(isinstance(i, dict) for i in value):
            problems.append(f"{column} is not an array of objects")
            value = []
        parsed[column] = value
    return parsed, problems


def known_sources(data: Dataset, request: Request) -> set[str]:
    """Every record ID that this case could legitimately cite on its decision date."""
    found = {request.case_id}
    found |= {a["ad_id"] for a in data.ads.values() if a["campaign_id"] == request.campaign_id}
    for scope in data.scopes(request.case_id):
        scope_id = scope["scope_id"]
        found.add(scope_id)
        found |= {r["limit_id"] for r in data.limits(scope_id, request.as_of)}
        for delivery in data.deliveries(scope_id, request.as_of):
            delivery_id = delivery["delivery_id"]
            found.add(delivery_id)
            found |= {r["report_id"] for r in data.funnel(delivery_id, request.as_of)}
            check = data.secondary(delivery_id, request.secondary_metric, request.as_of)
            if check:
                found.add(check["report_id"])
            segments = data.segments(delivery_id, request.as_of)
            found |= {r["segment_report_id"] for r in segments}
            found |= {r["comparison_id"] for r in data.tests(delivery_id, request.as_of)}
    return found | named_peer_deliveries(data, request)


def named_peer_deliveries(data: Dataset, request: Request) -> set[str]:
    """Peer deliveries of this campaign that the request itself names, visible at the cutoff."""
    found = set()
    for delivery_id in re.findall(r"\bdelivery_\d+\b", request.question):
        row = data.delivery(delivery_id, request.as_of)
        ad = data.ads[row["ad_id"]] if row else None
        if ad and ad["ad_source"] == "peer" and ad["campaign_id"] == request.campaign_id:
            found.add(delivery_id)
    return found


def decision_problems(
    data: Dataset, request: Request, row: Row, allocations: list[Any]
) -> list[str]:
    """Budget, eligibility, caps and the secondary limit."""
    problems = []
    options = {(c.ad_id, c.scope_id): c for c in candidates(data, request)}
    scopes = {s["scope_id"]: s for s in data.scopes(request.case_id)}
    per_scope: dict[str, float] = {}
    total = 0.0
    for line in allocations:
        ad_id, scope_id = line["ad_variant_id"], line["scope"]["scope_id"]
        amount = float(line["allocation_usd"])
        total += amount
        per_scope[scope_id] = per_scope.get(scope_id, 0.0) + amount
        option: Candidate | None = options.get((ad_id, scope_id))
        if amount <= 0:
            problems.append(f"{ad_id} has a non-positive allocation")
        if option is None:
            problems.append(f"{ad_id} in {scope_id} is not an eligible option with history")
        elif option.meets_limit(request) is not True:
            problems.append(f"{ad_id} in {scope_id} has not passed the secondary limit")
        limits = [r for r in data.limits(scope_id, request.as_of) if r["ad_id"] == ad_id]
        cap = limits[-1]["max_spend_usd"] if limits else None
        if cap is not None and amount > cap + _CENT:
            problems.append(f"{ad_id} exceeds its ad limit of {cap}")
    for scope_id, amount in per_scope.items():
        cap = scopes.get(scope_id, {}).get("max_spend_usd")
        if cap is not None and amount > cap + _CENT:
            problems.append(f"{scope_id} exceeds its cap of {cap}")
    if total > request.budget_usd + _CENT:
        problems.append("allocations exceed the budget")
    if abs(float(row["unallocated_budget_usd"]) - (request.budget_usd - total)) > _CENT:
        problems.append("unallocated budget does not equal budget minus allocations")
    return problems


def evidence_problems(
    data: Dataset, request: Request, refs: list[Any], allocations: list[Any]
) -> list[str]:
    """Citations exist, were visible at the cutoff and cover the funded ads."""
    problems = []
    if not refs:
        return ["no evidence is cited"]
    allowed = known_sources(data, request)
    unknown = sorted({r.get("source_id", "") for r in refs} - allowed)
    if unknown:
        problems.append(f"sources not visible to this case: {', '.join(unknown[:5])}")
    if any(not str(r.get("detail", "")).strip() for r in refs):
        problems.append("an evidence entry has no detail")
    cited = {r.get("source_id") for r in refs}
    options = {(c.ad_id, c.scope_id): c for c in candidates(data, request)}
    for line in allocations:
        option = options.get((line["ad_variant_id"], line["scope"]["scope_id"]))
        if option and not cited.intersection(option.report_ids):
            problems.append(f"no performance report cited for {line['ad_variant_id']}")
    return problems


def comparison_problems(comparisons: list[Any]) -> list[str]:
    problems = []
    for item in comparisons:
        lists = all(isinstance(item.get(k), list) for k in ("arms", "varied", "held_fixed"))
        if not lists:
            problems.append("a comparison is missing arms, varied or held_fixed")
        if item.get("status") == "analyzed" and not item.get("finding"):
            problems.append("an analyzed comparison has no finding")
        if item.get("status") == "proposed" and not item.get("decision_rule"):
            problems.append("a proposed test has no decision rule")
    return problems


_RAW_NAME = re.compile(r"\bscope_\d+\b|\b[a-z]+(?:_[a-z]+)+\b")
_ASKS_ROOM = re.compile(r"another dollar|how much room|still have room|could still expand", re.I)


def wording_problems(request: Request, text: str) -> list[str]:
    """The explanation must be readable, state the limit and answer a question about room."""
    problems = []
    if _RAW_NAME.search(text):
        problems.append("rationale uses internal IDs or field names")
    if "limit" not in text.lower() and f"{request.secondary_limit_pct:g}%" not in text:
        problems.append("rationale does not state the limit")
    if _ASKS_ROOM.search(request.question) and "room" not in text.lower():
        problems.append("the request asks about room and the rationale does not answer")
    return problems


def rationale_problems(row: Row, campaign_ads: set[str]) -> list[str]:
    text = row["rationale"].strip()
    if len(text) < 60:
        return ["rationale is missing or too short"]
    unknown = sorted(set(_AD_ID.findall(text)) - campaign_ads)
    return [f"rationale names unknown ads: {', '.join(unknown)}"] if unknown else []


def broken_tests(data: Dataset, request: Request) -> set[str]:
    """Comparisons where one group mixes bookable and unbookable markets."""
    seen: dict[tuple[str, str], set[bool]] = {}
    for scope in data.scopes(request.case_id):
        for delivery in data.deliveries(scope["scope_id"], request.as_of):
            for test in data.tests(delivery["delivery_id"], request.as_of):
                key = (test["comparison_id"], test["arm_id"])
                seen.setdefault(key, set()).add(bool(scope["eligible"]))
    return {comparison_id for (comparison_id, _), kinds in seen.items() if len(kinds) == 2}


def health_problems(data: Dataset, request: Request, row: Row, comparisons: list[Any]) -> list[str]:
    """A broken test must be called out in its finding and in the explanation."""
    broken = broken_tests(data, request)
    found = [c for c in comparisons if c.get("comparison_id") in broken]
    problems = [
        f"{c['comparison_id']} is broken and its finding does not say so"
        for c in found
        if "not a fair comparison" not in str(c.get("finding", "")).lower()
    ]
    if found and "not a fair comparison" not in row["rationale"].lower():
        problems.append("a broken test is not mentioned in the rationale")
    return problems


def row_problems(data: Dataset, request: Request, row: Row) -> dict[str, list[str]]:
    """Problems grouped under the three review questions of the task."""
    parsed, shape = parse_row(row)
    cited = {r.get("source_id") for r in parsed["evidence_refs_json"]}
    if shape:
        return {"evidence": [], "reasoning": shape, "decision": []}
    allocations = parsed["allocations_json"]
    ads = {a["ad_id"] for a in data.ads.values() if a["campaign_id"] == request.campaign_id}
    return {
        "evidence": evidence_problems(data, request, parsed["evidence_refs_json"], allocations)
        + [
            f"the named reference {d} is not cited"
            for d in sorted(named_peer_deliveries(data, request) - cited)
        ],
        "reasoning": comparison_problems(parsed["comparisons_json"])
        + rationale_problems(row, ads)
        + wording_problems(request, row["rationale"])
        + health_problems(data, request, row, parsed["comparisons_json"])
        + claim_problems(data, request, parsed, row["rationale"]),
        "decision": decision_problems(data, request, row, allocations),
    }
