"""Build and write output rows in the exact contract of problem_statement.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from agent.allocate import Allocation, Terms, unit_value
from agent.db import Request
from agent.metrics import CONFIRMED, Candidate

COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

Record = dict[str, Any]


def number(value: float) -> float | int:
    """Write whole amounts without a trailing .0."""
    return int(value) if float(value).is_integer() else round(value, 2)


def allocation_record(allocation: Allocation) -> Record:
    return {
        "ad_variant_id": allocation.ad_id,
        "scope": {"scope_id": allocation.scope_id},
        "allocation_usd": number(allocation.amount_usd),
    }


def _primary(request: Request, terms: Terms, candidate: Candidate) -> Record:
    value: float | None
    unit = "USD"
    if request.objective == "cost_per_outcome":
        name, value = "cost_per_outcome", candidate.cost_per_outcome()
    elif request.objective == "max_confirmed_outcomes":
        name, value, unit = "max_confirmed_outcomes", candidate.outcomes, "count"
    else:
        name, value = "net_value", candidate.net_value(*unit_value(request, terms, candidate.ad_id))
    status = candidate.outcome_status
    if status == CONFIRMED and value is None:
        status = "unavailable"
    return {"name": name, "value": value, "unit": unit, "status": status}


def metric_record(request: Request, terms: Terms, candidate: Candidate) -> Record:
    return {
        "ad_variant_id": candidate.ad_id,
        "scope": {"scope_id": candidate.scope_id},
        "spend_usd": number(candidate.spend_usd),
        "qualifying_outcomes": candidate.outcomes,
        "primary": _primary(request, terms, candidate),
        "secondary": {
            "name": request.secondary_metric,
            "value": candidate.rate_pct,
            "unit": "percent",
            "status": candidate.secondary_status,
            "operator": request.secondary_operator,
            "limit": number(request.secondary_limit_pct),
            "meets_limit": candidate.meets_limit(request),
        },
    }


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_row(
    request: Request,
    plan: list[Allocation],
    metrics: list[Record],
    creative: list[Record],
    comparisons: list[Record],
    evidence: list[Record],
    rationale: str,
) -> dict[str, str]:
    unallocated = round(request.budget_usd - sum(a.amount_usd for a in plan), 2)
    return {
        "case_id": request.case_id,
        "allocations_json": _compact([allocation_record(a) for a in plan]),
        "unallocated_budget_usd": str(number(unallocated)),
        "decision_metrics_json": _compact(metrics),
        "creative_recommendations_json": _compact(creative),
        "comparisons_json": _compact(comparisons),
        "evidence_refs_json": _compact(evidence),
        "rationale": " ".join(rationale.split()),
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """UTF-8 with LF line endings, one record per request."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
