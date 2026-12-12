"""The agent: read the request, gather evidence with tools, decide with code, explain, verify."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from typing import Any

from agent.allocate import Allocation, Terms, allocate, current_limit, quote_booking
from agent.creative import CreativeViewer
from agent.db import Dataset, Request
from agent.experiments import (
    completed_tests,
    decision_rule,
    held_fixed,
    price_test,
    reference_findings,
    result_text,
)
from agent.interpret import NoteRules, QuestionRules, prompt, read_note, read_question
from agent.llm import Message, ModelError, OllamaClient
from agent.metrics import Candidate, candidates
from agent.output import allocation_record, build_row, metric_record
from agent.tools import TOOL_SPECS, Toolbox
from agent.verify import filtered_sources, plan_problems, text_problems
from config import Settings

log = logging.getLogger(__name__)


def _list_of(properties: dict[str, Any]) -> dict[str, Any]:
    item = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "array", "items": item}


_TEXT = {"type": "string"}
_TEXTS = {"type": "array", "items": _TEXT}
_CREATIVE = {
    "ad_variant_id": _TEXT,
    "element": _TEXT,
    "proposed_change": _TEXT,
    "reference": _TEXT,
    "source_id": _TEXT,
}
_TEST = {"needed": {"type": "boolean"}, "arms": _TEXTS, "varied": _TEXTS}
_COMPARISON = {"comparison_id": _TEXT, "varied": _TEXTS, "held_fixed": _TEXTS}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": _TEXT,
        "creative_recommendations": _list_of(_CREATIVE),
        "comparison_notes": _list_of(_COMPARISON),
        "proposed_test": {"type": "object", "properties": _TEST, "required": list(_TEST)},
    },
    "required": ["rationale", "creative_recommendations", "comparison_notes", "proposed_test"],
}

_CREATIVE_ASK = re.compile(
    r"\b(creative|refresh|edit|visible|render|artwork|shot|opening|caption|video)\b", re.I
)

NoteMap = dict[tuple[str, str], NoteRules]


class CampaignAgent:
    """Produces one output row and one trace per request."""

    def __init__(
        self,
        data: Dataset,
        llm: OllamaClient,
        settings: Settings,
        writers: list[OllamaClient] | None = None,
    ) -> None:
        self.data, self.llm, self.settings = data, llm, settings
        self.writers = writers or []
        self.viewer = CreativeViewer(llm, data.data_dir)

    def run(self, request: Request) -> tuple[dict[str, str], dict[str, Any]]:
        options = candidates(self.data, request)
        trace: dict[str, Any] = {"case_id": request.case_id, "steps": [], "degraded": []}
        rules = self._read_rules(request, trace)
        notes = self._read_notes(request, options, trace)
        terms = self._terms(request, rules, options, notes, trace)
        plan = allocate(self.data, request, terms, options)
        problems = plan_problems(self.data, request, terms, options, plan)
        if problems:
            trace["degraded"] += problems
            plan = []
        trace["plan"] = [allocation_record(a) for a in plan]
        toolbox = Toolbox(self.data, self.viewer, request, options)
        facts = self._facts(request, rules, terms, options, plan, notes)
        answer = self._explain(request, facts, toolbox, options, plan, trace)
        tests = completed_tests(self.data, request)
        evidence = self._evidence(request, options, plan, tests, toolbox)
        known = {e["source_id"] for e in evidence}
        creative = [
            {**item, "ad_variant_id": item.get("ad_variant_id") or None}
            for item in filtered_sources(answer.get("creative_recommendations", []), known)
            if _asks_about_creative(request, rules)
        ]
        row = build_row(
            request,
            plan,
            [metric_record(request, terms, o) for o in options],
            creative,
            self._comparisons(request, rules, plan, notes, tests, answer),
            evidence,
            answer["rationale"],
        )
        return row, trace

    def fallback(self, request: Request, error: str) -> tuple[dict[str, str], dict[str, Any]]:
        """Code-only answer for a case the agent could not finish, so no row is lost."""
        options = candidates(self.data, request)
        terms = Terms()
        plan = allocate(self.data, request, terms, options)
        toolbox = Toolbox(self.data, self.viewer, request, options)
        tests = completed_tests(self.data, request)
        row = build_row(
            request,
            plan,
            [metric_record(request, terms, o) for o in options],
            [],
            self._comparisons(request, QuestionRules(), plan, {}, tests, {}),
            self._evidence(request, options, plan, tests, toolbox),
            self._summary(request, options, plan),
        )
        trace = {"case_id": request.case_id, "steps": [], "degraded": [f"agent failed: {error}"]}
        return row, trace

    def _read_rules(self, request: Request, trace: dict[str, Any]) -> QuestionRules:
        try:
            rules = read_question(self.llm, request)
        except ModelError as error:
            trace["degraded"].append(f"question not interpreted: {error}")
            rules = QuestionRules()
        trace["rules"] = {**asdict(rules), "shared_cap_ads": sorted(rules.shared_cap_ads)}
        return rules

    def _read_notes(
        self, request: Request, options: list[Candidate], trace: dict[str, Any]
    ) -> NoteMap:
        notes: NoteMap = {}
        for option in options:
            limit = current_limit(self.data, option, request.as_of)
            if limit is None:
                continue
            try:
                notes[(option.ad_id, option.scope_id)] = read_note(self.llm, limit["reason"])
            except ModelError as error:
                trace["degraded"].append(f"{limit['limit_id']} not interpreted: {error}")
        return notes

    def _terms(
        self,
        request: Request,
        rules: QuestionRules,
        options: list[Candidate],
        notes: NoteMap,
        trace: dict[str, Any],
    ) -> Terms:
        values = dict(rules.unit_value_by_ad)
        for (ad_id, _), note in notes.items():
            if note.contribution_usd is not None:
                values.setdefault(ad_id, note.contribution_usd)
        whole = rules.whole_booking_only or any(n.full_block for n in notes.values())
        terms = Terms(
            unit_value_by_ad=values,
            shared_cap_usd=rules.shared_cap_usd,
            shared_cap_ads=rules.shared_cap_ads,
            min_outcomes=rules.min_outcomes,
            whole_booking_only=whole,
        )
        terms.excluded = self._creative_exclusions(rules, options, notes, trace)
        self._apply_audit(request, rules, options, terms, trace)
        return terms

    def _creative_exclusions(
        self,
        rules: QuestionRules,
        options: list[Candidate],
        notes: NoteMap,
        trace: dict[str, Any],
    ) -> set[tuple[str, str]]:
        """Remove options whose delivered creative does not meet the placement rule."""
        wanted: dict[str, list[Candidate]] = {}
        for option in options:
            note = notes.get((option.ad_id, option.scope_id))
            requirement = (note.creative_requirement if note else "") or rules.required_creative
            if requirement:
                wanted.setdefault(requirement, []).append(option)
        excluded: set[tuple[str, str]] = set()
        for requirement, group in wanted.items():
            ads = [self.data.ads[a] for a in sorted({o.ad_id for o in group})]
            try:
                verdicts = self.viewer.matches(requirement, ads)
            except ModelError as error:
                trace["degraded"].append(f"creative rule not checked: {error}")
                verdicts = {}
            trace["steps"].append(
                {"tool": "match_creative", "requirement": requirement, "result": verdicts}
            )
            excluded |= {
                (o.ad_id, o.scope_id)
                for o in group
                if not verdicts.get(o.ad_id, {}).get("satisfies")
            }
        return excluded

    def _apply_audit(
        self,
        request: Request,
        rules: QuestionRules,
        options: list[Candidate],
        terms: Terms,
        trace: dict[str, Any],
    ) -> None:
        """Worst case: every unresolved item counts as a failure."""
        if not rules.audit:
            return
        audit = rules.audit
        rate = 100 * (audit["known_failures"] + audit["unresolved"]) / audit["cohort"]
        trace["steps"].append({"tool": "worst_case_audit", "rate_pct": rate, **audit})
        if rate <= request.secondary_limit_pct:
            return
        ads = [self.data.ads[a] for a in sorted({o.ad_id for o in options})]
        verdicts = self.viewer.matches(f"the {audit['variant']} version of the ad", ads)
        terms.excluded |= {
            (o.ad_id, o.scope_id) for o in options if verdicts.get(o.ad_id, {}).get("satisfies")
        }

    def _facts(
        self,
        request: Request,
        rules: QuestionRules,
        terms: Terms,
        options: list[Candidate],
        plan: list[Allocation],
        notes: NoteMap,
    ) -> str:
        lines = [
            f"Request ({request.as_of}): {request.question}",
            f"Budget ${request.budget_usd:g}. Goal: {request.objective}. Limit: "
            f"{request.secondary_metric} {request.secondary_operator} "
            f"{request.secondary_limit_pct:g}%.",
            "Campaign brief:",
            self.data.brief(request.campaign_id),
            "Options (calculated by code):",
        ]
        scopes = {s["scope_id"]: s for s in self.data.scopes(request.case_id)}
        lines += [self._option_line(request, terms, o, scopes[o.scope_id]) for o in options]
        ineligible = [s for s in scopes.values() if not s["eligible"]]
        if ineligible:
            listed = ", ".join(
                f"{s['scope_id']} ({s['region']}, {s['audience']})" for s in ineligible
            )
            lines.append(f"Not bookable: {listed}")
        funded = ", ".join(f"{a.ad_id} in {a.scope_id} ${a.amount_usd:g}" for a in plan)
        rollout = sum(a.amount_usd for a in plan)
        lines.append(
            f"Plan (final): {funded or 'nothing'}. "
            f"Unallocated ${request.budget_usd - rollout:g}."
        )
        lines += [text for _, text in reference_findings(self.data, request)]
        if _asks_about_creative(request, rules):
            lines.append(
                "The request asks about creative: give at least one creative_recommendations "
                "entry that names a timestamp, image detail or line of copy, with its source_id."
            )
        priced = price_test(request, rules, list(notes.values()), rollout)
        if priced:
            lines.append(f"Test pricing (calculated): {json.dumps(priced)}")
        return "\n".join(lines)

    def _option_line(
        self, request: Request, terms: Terms, option: Candidate, scope: dict[str, Any]
    ) -> str:
        record = metric_record(request, terms, option)
        line = (
            f"- {option.ad_id} in {option.scope_id} ({scope['region']}, cap "
            f"${scope['max_spend_usd']}): spent ${option.spend_usd:g}, {option.outcomes} "
            f"outcomes, {record['primary']['name']} {record['primary']['value']}, "
            f"{request.secondary_metric} {option.rate_pct}% ({option.secondary_status}), "
            f"passes={option.meets_limit(request)}."
        )
        if terms.whole_booking_only:
            booking = quote_booking(self.data, request, terms, option)
            if booking:
                line += (
                    f" Full block ${booking.price_usd:g}: {booking.projected_outcomes} "
                    "projected outcomes"
                )
                if booking.projected_net_usd is not None:
                    line += f", projected net ${booking.projected_net_usd:g}"
                line += "."
        if (option.ad_id, option.scope_id) in terms.excluded:
            line += " Creative does not meet the placement rule."
        return line

    def _explain(
        self,
        request: Request,
        facts: str,
        toolbox: Toolbox,
        options: list[Candidate],
        plan: list[Allocation],
        trace: dict[str, Any],
    ) -> dict[str, Any]:
        """Look at the evidence, let the model ask for more, then write and verify."""
        try:
            seen = self._inspect_funded(toolbox, plan, trace)
            messages: list[Message] = [
                {"role": "system", "content": prompt("analyst")},
                {"role": "user", "content": f"{facts}{seen}"},
            ]
            self._gather(messages, toolbox, trace)
            known = {o.ad_id for o in options} | set(toolbox.sources)
            answer = self._write_with_fallback(messages, known, trace)
        except ModelError as error:
            trace["degraded"].append(f"explanation unavailable: {error}")
            return {"rationale": self._summary(request, options, plan)}
        if answer.pop("unverified", False):
            trace["degraded"].append("rationale failed verification; used calculated summary")
            answer["rationale"] = self._summary(request, options, plan)
        return answer

    def _inspect_funded(
        self, toolbox: Toolbox, plan: list[Allocation], trace: dict[str, Any]
    ) -> str:
        """Code always reads the funded creatives, so no answer is written without them."""
        calls: list[tuple[str, dict[str, Any]]] = [("get_ab_tests", {})]
        for ad_id in sorted({a.ad_id for a in plan}):
            calls.append(("inspect_creative", {"ad_id": ad_id}))
            if str(self.data.ads[ad_id]["media_path"]).endswith(".mp4"):
                calls.append(("get_video_segments", {"ad_id": ad_id}))
        parts = []
        for name, arguments in calls:
            result = toolbox.run(name, arguments)
            trace["steps"].append({"tool": name, "by": "code", "result": result[:600]})
            parts.append(f"[{name} {arguments.get('ad_id', '')}] {result}")
        return "\n\nAlready looked up:\n" + "\n".join(parts)

    def _write_with_fallback(
        self, messages: list[Message], known: set[str], trace: dict[str, Any]
    ) -> dict[str, Any]:
        """Try each writer in order; the agent model writes if none is available."""
        for writer in self.writers:
            try:
                return self._write(writer, messages, known, trace)
            except ModelError as error:
                trace["steps"].append(
                    {"tool": "writer_unavailable", "model": writer.model, "error": str(error)[:200]}
                )
        return self._write(self.llm, messages, known, trace)

    def _write(
        self,
        writer: OllamaClient,
        messages: list[Message],
        known: set[str],
        trace: dict[str, Any],
    ) -> dict[str, Any]:
        """Structured answer that must pass the text checks."""
        if writer is self.llm:
            history = [*messages, {"role": "user", "content": prompt("final_answer")}]
        else:
            history = _as_single_request(messages)
        answer: dict[str, Any] = {}
        for attempt in range(self.settings.max_retries):
            answer = writer.structured(history, ANSWER_SCHEMA, max_tokens=1400)
            evidence = "\n".join(str(m.get("content", "")) for m in history)
            problems = text_problems(answer.get("rationale", ""), evidence, known)
            trace["steps"].append(
                {
                    "tool": "verify_answer",
                    "model": writer.model,
                    "attempt": attempt + 1,
                    "problems": problems,
                }
            )
            if not problems:
                return answer
            history += [
                {"role": "assistant", "content": json.dumps(answer)},
                {"role": "user", "content": f"Fix these problems: {'; '.join(problems)}"},
            ]
        return {**answer, "unverified": True}

    def _gather(self, messages: list[Message], toolbox: Toolbox, trace: dict[str, Any]) -> None:
        seen: set[str] = set()
        for _ in range(self.settings.max_agent_steps):
            reply = self.llm.chat(messages, tools=TOOL_SPECS, max_tokens=600)
            if not reply.tool_calls:
                return
            messages.append(
                {"role": "assistant", "content": reply.content, "tool_calls": reply.tool_calls}
            )
            for call in reply.tool_calls:
                name = call["function"]["name"]
                arguments = call["function"].get("arguments") or {}
                signature = f"{name}:{json.dumps(arguments, sort_keys=True)}"
                result = (
                    "already provided above"
                    if signature in seen
                    else toolbox.run(name, arguments)
                )
                seen.add(signature)
                trace["steps"].append(
                    {"tool": name, "arguments": arguments, "result": result[:600]}
                )
                messages.append({"role": "tool", "tool_name": name, "content": result})

    def _summary(
        self, request: Request, options: list[Candidate], plan: list[Allocation]
    ) -> str:
        """Plain factual explanation used only if the model's text cannot be trusted."""
        by_key = {(c.ad_id, c.scope_id): c for c in options}
        parts = []
        for line in plan:
            option = by_key[(line.ad_id, line.scope_id)]
            parts.append(
                f"${line.amount_usd:g} to {line.ad_id} in {line.scope_id}: {option.outcomes} "
                f"outcomes on ${option.spend_usd:g} with {request.secondary_metric} "
                f"{option.rate_pct}%."
            )
        failed = sorted({c.ad_id for c in options if c.meets_limit(request) is False})
        if failed:
            parts.append(f"Over the limit: {', '.join(failed)}.")
        left = request.budget_usd - sum(a.amount_usd for a in plan)
        parts.append(f"${left:g} stays unallocated for lack of further supported room.")
        return " ".join(parts)

    def _comparisons(
        self,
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
        proposal = answer.get("proposed_test") or {}
        if rules.wants_test_proposal and proposal.get("arms") and proposal.get("varied"):
            keys = {(a.ad_id, a.scope_id) for a in plan}
            funded = [o for o in candidates(self.data, request) if (o.ad_id, o.scope_id) in keys]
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

    def _evidence(
        self,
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
        for scope in self.data.scopes(request.case_id):
            state = (
                f"eligible, cap ${scope['max_spend_usd']}" if scope["eligible"] else "not eligible"
            )
            refs[scope["scope_id"]] = f"{scope['region']}: {state}"
        funded = {(a.ad_id, a.scope_id) for a in plan}
        for option in options:
            refs.update(self._report_refs(request, option))
            limit = current_limit(self.data, option, request.as_of)
            if limit:
                refs[limit["limit_id"]] = f"{option.ad_id}: {limit['reason'][:200]}"
            if (option.ad_id, option.scope_id) in funded:
                for delivery in option.delivery_ids:
                    refs[delivery] = (
                        f"{option.ad_id} in {option.scope_id}, historical spend "
                        f"${option.spend_usd:g}"
                    )
        for test in tests:
            refs[test["comparison_id"]] = result_text(request, test)[:300]
        refs.update(toolbox.sources)
        refs.update(reference_findings(self.data, request))
        return [{"source_id": k, "detail": v} for k, v in refs.items()]

    def _report_refs(self, request: Request, option: Candidate) -> dict[str, str]:
        refs: dict[str, str] = {}
        for delivery in option.delivery_ids:
            outcome = self.data.outcome(delivery, request.success_event, request.as_of)
            check = self.data.secondary(delivery, request.secondary_metric, request.as_of)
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


def _as_single_request(messages: list[Message]) -> list[Message]:
    """Restate the gathered evidence as one request, so any model can write from it."""
    evidence = "\n\n".join(
        f"[{m['tool_name']}] {m['content']}" for m in messages if m["role"] == "tool"
    )
    extra = f"\n\nMore evidence:\n{evidence}" if evidence else ""
    body = f"{messages[1]['content']}{extra}\n\n{prompt('final_answer')}"
    return [messages[0], {"role": "user", "content": body}]


def _asks_about_creative(request: Request, rules: QuestionRules) -> bool:
    asked = rules.wants_test_proposal or bool(rules.required_creative)
    return asked or bool(_CREATIVE_ASK.search(request.question))
