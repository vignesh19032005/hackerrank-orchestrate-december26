"""The comparison and citation columns of one row, and which sources each may name."""

from __future__ import annotations

import re
from typing import Any

from agent.allocate import Allocation, current_limit
from agent.attribution import describe_comparison
from agent.db import Dataset, Request
from agent.experiments import (
    decision_rule,
    held_fixed,
    price_test,
    reference_findings,
    result_text,
)
from agent.interpret import NoteRules, QuestionRules
from agent.metrics import Candidate, candidates
from agent.peers import peer_evidence
from agent.tools import Toolbox

_CREATIVE_ASK = re.compile(
    r"\b(refresh|edit|rewrite|re-?shoot|next (shot|version|edit|creative|treatment)|"
    r"keep visible|should .{0,40}\b(keep|change|show))\b",
    re.I,
)

NoteMap = dict[tuple[str, str], NoteRules]


def comparisons(
    data: Dataset,
    request: Request,
    rules: QuestionRules,
    plan: list[Allocation],
    notes: NoteMap,
    tests: list[dict[str, Any]],
    answer: dict[str, Any],
) -> list[dict[str, Any]]:
    written = {n.get("comparison_id"): n for n in answer.get("comparison_notes", [])}
    records: list[dict[str, Any]] = []
    for test in tests:
        note = written.get(test["comparison_id"], {})
        records.append(
            {
                "status": "analyzed",
                "comparison_id": test["comparison_id"],
                "arms": [a["arm_id"] for a in test["arms"]],
                "varied": note.get("varied") or [test["changed_element"]],
                "held_fixed": note.get("held_fixed") or [test["held_fixed"]],
                "finding": result_text(request, test),
            }
        )
        describe_comparison(data, test, records[-1])
    proposal = answer.get("proposed_test") or {}
    if rules.wants_test_proposal and proposal.get("arms") and proposal.get("varied"):
        keys = {(a.ad_id, a.scope_id) for a in plan}
        funded = [o for o in candidates(data, request) if (o.ad_id, o.scope_id) in keys]
        rollout = sum(a.amount_usd for a in plan)
        records.append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": proposal["arms"],
                "varied": proposal["varied"],
                "held_fixed": held_fixed(proposal["varied"]),
                "decision_rule": decision_rule(request, funded),
                **price_test(request, rules, list(notes.values()), rollout),
            }
        )
    return records


def evidence(
    data: Dataset,
    request: Request,
    options: list[Candidate],
    plan: list[Allocation],
    tests: list[dict[str, Any]],
    toolbox: Toolbox,
) -> list[dict[str, str]]:
    """Cite every record the numbers came from, with the claim it supports."""
    refs: dict[str, str] = {
        request.case_id: f"Budget ${request.budget_usd:g}, {request.secondary_metric} "
        f"{request.secondary_operator} {request.secondary_limit_pct:g}%, "
        f"cutoff {request.as_of}"
    }
    for scope in data.scopes(request.case_id):
        if scope["eligible"]:
            refs[scope["scope_id"]] = f"{scope['region']}: eligible, cap ${scope['max_spend_usd']}"
    funded = {(a.ad_id, a.scope_id) for a in plan}
    for option in options:
        refs.update(report_refs(data, request, option))
        limit = current_limit(data, option, request.as_of)
        if limit:
            refs[limit["limit_id"]] = f"{option.ad_id}: {limit['reason'][:200]}"
        if (option.ad_id, option.scope_id) in funded:
            for delivery in option.delivery_ids:
                refs[delivery] = (
                    f"{option.ad_id} in {option.scope_id}, historical spend ${option.spend_usd:g}"
                )
    for test in tests:
        refs[test["comparison_id"]] = result_text(request, test)[:300]
    refs.update(toolbox.sources)
    refs.update(reference_findings(data, request))
    refs.update(peer_evidence(data, request))
    return [{"source_id": k, "detail": v} for k, v in refs.items()]


def report_refs(data: Dataset, request: Request, option: Candidate) -> dict[str, str]:
    refs: dict[str, str] = {}
    for delivery in option.delivery_ids:
        outcome = data.outcome(delivery, request.success_event, request.as_of)
        check = data.secondary(delivery, request.secondary_metric, request.as_of)
        if outcome:
            refs[outcome["report_id"]] = (
                f"{option.ad_id} in {option.scope_id}: {outcome['count']} qualifying outcomes"
            )
        if check:
            refs[check["report_id"]] = (
                f"{option.ad_id}: {check['numerator']} of {check['denominator']} "
                f"for {request.secondary_metric}"
                if check["numerator"] is not None
                else f"{option.ad_id}: result pending until {check['settles_on']}"
            )
    return refs


def supporting(
    refs: list[dict[str, str]], creative: list[dict[str, Any]], about_creative: bool
) -> list[dict[str, str]]:
    """Keep a creative source only when some advice or placement rule rests on it."""
    used = {c.get("source_id") for c in creative} | {c.get("ad_variant_id") for c in creative}
    kept = []
    for ref in refs:
        kind = ref["source_id"].rsplit("_", 1)[0]
        if kind == "video-segment" and ref["source_id"] not in used:
            continue
        if kind == "ad" and not (about_creative or ref["source_id"] in used):
            continue
        kept.append(ref)
    return kept


def asks_about_creative(request: Request, rules: QuestionRules) -> bool:
    asked = rules.wants_test_proposal or bool(rules.required_creative)
    return asked or bool(_CREATIVE_ASK.search(request.question))
