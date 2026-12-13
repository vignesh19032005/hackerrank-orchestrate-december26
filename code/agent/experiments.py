"""Completed A/B results and the cost and timing of a proposed test. All arithmetic is here."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any

from agent.caveats import UNFAIR, break_reason, several_changes
from agent.db import Dataset, Request, Row
from agent.interpret import NoteRules, QuestionRules
from agent.metrics import Candidate, build_candidate


def completed_tests(data: Dataset, request: Request) -> list[dict[str, Any]]:
    """Comparisons with at least two arms delivered in an eligible scope of this case."""
    found: dict[str, dict[str, list[tuple[Row, Row]]]] = {}
    records: dict[str, list[Row]] = {}
    for scope in data.scopes(request.case_id):
        for delivery in data.deliveries(scope["scope_id"], request.as_of):
            for test in data.tests(delivery["delivery_id"], request.as_of):
                arms = found.setdefault(test["comparison_id"], {})
                arms.setdefault(test["arm_id"], []).append((scope, delivery))
                records.setdefault(test["comparison_id"], []).append(test)
    return [
        _summarise(data, request, comparison_id, arms, records[comparison_id])
        for comparison_id, arms in sorted(found.items())
        if len(arms) >= 2
    ]


def _summarise(
    data: Dataset,
    request: Request,
    comparison_id: str,
    arms: dict[str, list[tuple[Row, Row]]],
    records: list[Row],
) -> dict[str, Any]:
    """Per-arm figures. A batch from a market the case cannot book breaks the comparison."""
    summaries = []
    left_out_usd = 0.0
    for arm_id, pairs in sorted(arms.items()):
        inside = [pair for pair in pairs if pair[0]["eligible"]]
        if inside and len(inside) < len(pairs):
            left_out_usd += sum(d["spend_usd"] for s, d in pairs if not s["eligible"])
            pairs = inside
        pooled = build_candidate(data, request, pairs[0][0], [d for _, d in pairs])
        summaries.append(_arm_summary(arm_id, request, pooled))
    result = {
        "comparison_id": comparison_id,
        "arms": summaries,
        "changed_element": records[-1]["changed_element"],
        "held_fixed": records[-1]["held_fixed"],
        "assignment": records[-1]["assignment_method"],
    }
    if left_out_usd:
        reason = break_reason([r["assignment_method"] for r in records])
        result["not_fair"] = reason
        result["left_out_usd"] = round(left_out_usd, 2)
    return result


def _arm_summary(arm_id: str, request: Request, pooled: Candidate) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "ad_id": pooled.ad_id,
        "scope_id": pooled.scope_id,
        "delivery_ids": pooled.delivery_ids,
        "report_ids": pooled.report_ids,
        "spend_usd": pooled.spend_usd,
        "outcomes": pooled.outcomes,
        "cost_per_outcome": pooled.cost_per_outcome(),
        "secondary_pct": pooled.rate_pct,
        "secondary_status": pooled.secondary_status,
        "meets_limit": pooled.meets_limit(request),
    }


def result_text(request: Request, test: dict[str, Any]) -> str:
    """One factual sentence per arm, safe to quote."""
    parts = []
    for arm in test["arms"]:
        cost = (
            f"${arm['cost_per_outcome']} per outcome ({arm['outcomes']} on ${arm['spend_usd']:g})"
            if arm["cost_per_outcome"] is not None
            else f"no cost per outcome yet (${arm['spend_usd']:g} spent)"
        )
        if arm["secondary_pct"] is None:
            check = f"{request.secondary_metric} {arm['secondary_status']}"
        else:
            verdict = "passes" if arm["meets_limit"] else "fails"
            check = f"{request.secondary_metric} {arm['secondary_pct']}% {verdict}"
        parts.append(f"{arm['arm_id']} ({arm['ad_id']}): {cost}, {check}.")
    if test.get("not_fair"):
        warning = (
            f"{UNFAIR}: {test['not_fair']} A batch from outside this request's markets "
            f"(${test['left_out_usd']:g}) is left out of these figures."
        )
        parts.insert(0, warning)
    elif several_changes(test["changed_element"]):
        parts.append("More than one thing changed, so the result belongs to the whole ad.")
    return " ".join(parts)


_PER_ARM = re.compile(
    r"\$(\d+(?:\.\d+)?)(?:[- ]per[- ]arm| (?:of media )?(?:for|per) (?:each )?arm)", re.I
)


def _stated_per_arm(question: str) -> float:
    """Media per arm written in the request itself."""
    found = _PER_ARM.search(question)
    return float(found.group(1)) if found else 0.0


def price_test(
    request: Request,
    rules: QuestionRules,
    notes: list[NoteRules],
    rollout_usd: float,
) -> dict[str, Any]:
    """Cost, budget fit and timing of a two-arm test, if prices were quoted."""
    terms = next((n.test_terms for n in notes if n.test_terms), {})
    media = rules.test_media_per_arm_usd or float(terms.get("media_per_arm_usd") or 0)
    media = media or _stated_per_arm(request.question)
    if not media:
        return {}
    fee = rules.test_setup_fee_usd or float(terms.get("setup_fee_usd") or 0)
    cost = round(2 * media + fee, 2)
    available = round(request.budget_usd - rollout_usd, 2)
    priced: dict[str, Any] = {
        "estimated_cost_usd": cost,
        "available_for_test_usd": available,
        "fits_budget": cost <= available + 1e-9,
    }
    ready = _ready_date(terms)
    if ready and rules.result_needed_by:
        priced["result_ready_date"] = ready.isoformat()
        priced["fits_deadline"] = ready.isoformat() <= rules.result_needed_by
    size = float(terms.get("recipients_per_arm") or 0)
    if size:
        priced["recipients_per_arm"] = int(size)
        available_people = float(terms.get("available_per_arm") or 0)
        if available_people:
            priced["fits_audience"] = size <= available_people
    return priced


HELD_FIXED = ["audience", "placement", "offer", "call to action", "copy", "media", "spend per arm"]


_SAME_ELEMENT = {
    "media": r"video|image|opening|shot|scene|frame|visual|media",
    "copy": r"copy|caption|headline|text|line|wording",
    "call to action": r"button|cta|call to action",
}


def held_fixed(varied: list[str]) -> list[str]:
    """Everything a clean test keeps the same: all of the list except what is being changed."""
    changed = " ".join(varied).lower()
    return [
        item
        for item in HELD_FIXED
        if item not in changed and not re.search(rf"\b({_SAME_ELEMENT.get(item, item)})", changed)
    ]


def decision_rule(request: Request, funded: list[Candidate]) -> str:
    """When to switch, stated with the client's real goal, limit and current best figure."""
    event = request.success_event.replace("_", " ")
    costs = [c for c in (f.cost_per_outcome() for f in funded) if c is not None]
    if request.objective == "cost_per_outcome" and costs:
        goal = f"costs less than ${min(costs):g} per {event}"
    elif request.objective == "net_value":
        goal = "returns more net value per dollar than the current ad"
    else:
        goal = f"delivers more {event} per dollar than the current ad"
    metric = request.secondary_metric.replace("_", " ")
    bound = "at or below" if request.secondary_operator == "<=" else "at or above"
    return (
        f"Switch to the new version only if it {goal} and keeps {metric} {bound} "
        f"{request.secondary_limit_pct:g}% once both arms have settled."
    )


def reference_findings(data: Dataset, request: Request) -> list[tuple[str, str]]:
    """Judge each delivery the request names as a reference: can it compare on the goal?"""
    named = set(re.findall(r"\bdelivery_\d+\b", request.question))
    findings = []
    for scope in data.scopes(request.case_id):
        for row in data.deliveries(scope["scope_id"], request.as_of):
            if row["delivery_id"] not in named:
                continue
            reports = data.funnel(row["delivery_id"], request.as_of)
            events = sorted({r["event"] for r in reports})
            gaps = []
            if not data.outcome(row["delivery_id"], request.success_event, request.as_of):
                seen = ", ".join(events) or "nothing"
                gaps.append(f"it reports {seen}, not {request.success_event}")
            if not data.secondary(row["delivery_id"], request.secondary_metric, request.as_of):
                gaps.append(f"it has no {request.secondary_metric}")
            if not scope["eligible"]:
                gaps.append("its placement is not eligible for this request")
            verdict = (
                f"is NOT a usable benchmark: {'; '.join(gaps)}."
                if gaps
                else "measures the same goal and limit in an eligible placement."
            )
            findings.append((row["delivery_id"], f"Reference {row['delivery_id']} {verdict}"))
    return findings


def _ready_date(terms: dict[str, Any]) -> date | None:
    """Start date is day zero; add delivery days, then review days."""
    size = float(terms.get("recipients_per_arm") or 0)
    daily = float(terms.get("daily_per_arm") or 0)
    try:
        start = date.fromisoformat(str(terms.get("start_date", "")))
    except ValueError:
        return None
    if not size or not daily:
        return None
    return start + timedelta(days=math.ceil(size / daily) + int(terms.get("review_days") or 0))
