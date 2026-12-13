"""The agent: read the request, gather evidence with tools, decide with code, explain, verify."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from agent.allocate import Allocation, Terms, allocate, current_limit, quote_booking
from agent.answers import computed_shares, finish
from agent.attribution import hedge_creative
from agent.creative import CreativeViewer
from agent.db import Dataset, Request
from agent.experiments import completed_tests, price_test, reference_findings
from agent.explain import Explainer
from agent.interpret import QuestionRules, read_note, read_question
from agent.leftover import may_mention_waiting, waiting_items, why_left
from agent.llm import ModelError, OllamaClient
from agent.metrics import Candidate, candidates
from agent.output import allocation_record, build_row, metric_record
from agent.quotes import check_quotes
from agent.records import NoteMap, asks_about_creative, comparisons, evidence, supporting
from agent.tools import Toolbox
from agent.verify import filtered_sources, plan_problems
from config import Settings


class CampaignAgent:
    """Produces one output row and one trace per request."""

    def __init__(
        self,
        data: Dataset,
        llm: OllamaClient,
        settings: Settings,
        writers: list[OllamaClient] | None = None,
        reviewer: OllamaClient | None = None,
    ) -> None:
        self.data, self.llm, self.settings = data, llm, settings
        self.viewer = CreativeViewer(llm, data.data_dir)
        self.explainer = Explainer(data, llm, settings, writers or [], reviewer)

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
        may_wait = self._may_wait(request, options)
        tests = completed_tests(self.data, request)
        finished = self._finisher(request, options, plan, terms, rules, notes, tests)
        answer = self.explainer.explain(
            facts,
            toolbox,
            {o.ad_id for o in options},
            plan,
            trace,
            may_wait,
            lambda: self._summary(request, options, plan),
            finished,
        )
        read = evidence(self.data, request, options, plan, tests, toolbox)
        creative = [
            {**item, "ad_variant_id": item.get("ad_variant_id") or None}
            for item in filtered_sources(
                answer.get("creative_recommendations", []), {e["source_id"] for e in read}
            )
            if asks_about_creative(request, rules)
        ]
        creative = check_quotes(self.data, self.viewer, creative, trace)
        cited = supporting(read, creative, bool(rules.required_creative or creative))
        row = build_row(
            request,
            plan,
            [metric_record(request, terms, o) for o in options],
            hedge_creative(self.data, creative, tests),
            comparisons(self.data, request, rules, plan, notes, tests, answer),
            cited,
            finished(answer["rationale"], answer),
        )
        return row, trace

    def fallback(self, request: Request, error: str) -> tuple[dict[str, str], dict[str, Any]]:
        """Code-only answer for a case the agent could not finish, so no row is lost."""
        options = candidates(self.data, request)
        terms = Terms()
        plan = allocate(self.data, request, terms, options)
        toolbox = Toolbox(self.data, self.viewer, request, options)
        tests = completed_tests(self.data, request)
        compared = comparisons(self.data, request, QuestionRules(), plan, {}, tests, {})
        summary = self._summary(request, options, plan, terms)
        row = build_row(
            request,
            plan,
            [metric_record(request, terms, o) for o in options],
            [],
            compared,
            evidence(self.data, request, options, plan, tests, toolbox),
            finish(summary, self.data, request, options, plan, terms, compared),
        )
        trace = {"case_id": request.case_id, "steps": [], "degraded": [f"agent failed: {error}"]}
        return row, trace

    def _may_wait(self, request: Request, options: list[Candidate]) -> bool:
        texts = [request.question]
        texts += [text for _, text in reference_findings(self.data, request)]
        for option in options:
            limit = current_limit(self.data, option, request.as_of)
            if limit:
                texts.append(limit["reason"])
        return may_mention_waiting(waiting_items(request, options), texts)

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
        terms.excluded = self._creative_exclusions(request, rules, options, notes, terms, trace)
        self._apply_audit(request, rules, options, terms, trace)
        return terms

    def _creative_exclusions(
        self,
        request: Request,
        rules: QuestionRules,
        options: list[Candidate],
        notes: NoteMap,
        terms: Terms,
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
            first = notes.get((group[0].ad_id, group[0].scope_id))
            source = first.text if first and first.creative_requirement else ""
            ads = [self.data.ads[a] for a in sorted({o.ad_id for o in group})]
            scopes = {o.scope_id for o in group}
            spans = {a["ad_id"]: self.data.played(a["ad_id"], scopes, request.as_of) for a in ads}
            played = {ad_id: span for ad_id, span in spans.items() if span}
            try:
                verdicts = self.viewer.matches(requirement, ads, played, source)
            except ModelError as error:
                trace["degraded"].append(f"creative rule not checked: {error}")
                verdicts = {}
            trace["steps"].append(
                {
                    "tool": "match_creative",
                    "requirement": requirement,
                    "played_seconds": played,
                    "result": verdicts,
                }
            )
            failed = [o for o in group if not verdicts.get(o.ad_id, {}).get("satisfies")]
            excluded |= {(o.ad_id, o.scope_id) for o in failed}
            terms.exclusion_reasons.update(
                {o.ad_id: str(verdicts.get(o.ad_id, {}).get("reason", "")) for o in failed}
            )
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
            f"Plan (final): {funded or 'nothing'}. Unallocated ${request.budget_usd - rollout:g}."
        )
        lines += [text for _, text in reference_findings(self.data, request)]
        left = why_left(self.data, request, terms, options, plan)
        if left:
            lines.append(f"Why money is left over (calculated): {'; '.join(left)}.")
        waiting = waiting_items(request, options)
        lines.append(f"Results not settled yet: {'; '.join(waiting) or 'none'}.")
        lines += computed_shares(self.data, request, options)
        lines += [
            f"Test health: {t['comparison_id']} is not a fair comparison ({t['not_fair']}) "
            "Do not credit the changed element or call either arm the winner."
            for t in completed_tests(self.data, request)
            if t.get("not_fair")
        ]
        if asks_about_creative(request, rules):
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

    def _summary(
        self,
        request: Request,
        options: list[Candidate],
        plan: list[Allocation],
        terms: Terms | None = None,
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
        if left >= 0.01:
            reasons = why_left(self.data, request, terms or Terms(), options, plan)
            why = "; ".join(reasons) or "no eligible market can take it"
            parts.append(f"${left:g} stays unallocated: {why}.")
        return " ".join(parts)

    def _finisher(
        self,
        request: Request,
        options: list[Candidate],
        plan: list[Allocation],
        terms: Terms,
        rules: QuestionRules,
        notes: NoteMap,
        tests: list[dict[str, Any]],
    ) -> Callable[[str, dict[str, Any]], str]:
        """The code-written additions, applied to any draft of the model's text."""

        def finished(text: str, answer: dict[str, Any]) -> str:
            compared = comparisons(self.data, request, rules, plan, notes, tests, answer)
            return finish(text, self.data, request, options, plan, terms, compared)

        return finished
