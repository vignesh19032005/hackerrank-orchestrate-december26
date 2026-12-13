"""Gather evidence with tools, write the explanation, verify it and optionally review it."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from agent.allocate import Allocation
from agent.db import Dataset
from agent.interpret import prompt
from agent.leftover import without_waiting
from agent.llm import Message, ModelError, OllamaClient
from agent.review import revise
from agent.tools import TOOL_SPECS, Toolbox
from agent.verify import MIN_RATIONALE_CHARS, text_problems
from config import Settings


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


class Explainer:
    """The model-driven part: what to look up, what to say, and whether it holds."""

    def __init__(
        self,
        data: Dataset,
        llm: OllamaClient,
        settings: Settings,
        writers: list[OllamaClient],
        reviewer: OllamaClient | None,
    ) -> None:
        self.data, self.llm, self.settings = data, llm, settings
        self.writers, self.reviewer = writers, reviewer

    def explain(
        self,
        facts: str,
        toolbox: Toolbox,
        known_ads: set[str],
        plan: list[Allocation],
        trace: dict[str, Any],
        may_wait: bool,
        summary: Callable[[], str],
        finished: Callable[[str, dict[str, Any]], str],
    ) -> dict[str, Any]:
        """Look at the evidence, let the model ask for more, then write and verify."""
        try:
            seen = self._inspect_funded(toolbox, plan, trace)
            messages: list[Message] = [
                {"role": "system", "content": prompt("analyst")},
                {"role": "user", "content": f"{facts}{seen}"},
            ]
            self._gather(messages, toolbox, trace)
            known = known_ads | set(toolbox.sources)
            answer = self._write_with_fallback(messages, known, trace, may_wait)
            if self.reviewer and not answer.get("unverified"):
                self._review(messages, answer, known, trace, may_wait, finished)
        except ModelError as error:
            trace["degraded"].append(f"explanation unavailable: {error}")
            return {"rationale": summary()}
        if answer.pop("unverified", False):
            trimmed = "" if may_wait else without_waiting(answer.get("rationale", ""))
            evidence = _evidence_text(messages)
            if len(trimmed) >= MIN_RATIONALE_CHARS and not text_problems(trimmed, evidence, known):
                trace["steps"].append({"tool": "removed_waiting_claim"})
                answer["rationale"] = trimmed
            else:
                trace["degraded"].append("rationale failed verification; used calculated summary")
                answer["rationale"] = summary()
        return answer

    def _review(
        self,
        messages: list[Message],
        answer: dict[str, Any],
        known: set[str],
        trace: dict[str, Any],
        may_wait: bool,
        finished: Callable[[str, dict[str, Any]], str],
    ) -> None:
        """Let a second model question the text; the writer answers, the code checks."""
        if self.reviewer is None:
            return
        answer["rationale"], step = revise(
            self.reviewer,
            self.writers[0] if self.writers else self.llm,
            _as_single_request(messages),
            answer,
            lambda text: finished(text, answer),
            _evidence_text(messages),
            known,
            may_wait,
            ANSWER_SCHEMA,
        )
        trace["steps"].append(step)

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
        self, messages: list[Message], known: set[str], trace: dict[str, Any], may_wait: bool
    ) -> dict[str, Any]:
        """Try each writer in order; the agent model writes if none is available."""
        for writer in self.writers:
            try:
                return self._write(writer, messages, known, trace, may_wait)
            except ModelError as error:
                trace["steps"].append(
                    {"tool": "writer_unavailable", "model": writer.model, "error": str(error)[:200]}
                )
        return self._write(self.llm, messages, known, trace, may_wait)

    def _write(
        self,
        writer: OllamaClient,
        messages: list[Message],
        known: set[str],
        trace: dict[str, Any],
        may_wait: bool,
    ) -> dict[str, Any]:
        """Structured answer that must pass the text checks."""
        if writer is self.llm:
            history = [*messages, {"role": "user", "content": prompt("final_answer")}]
        else:
            history = _as_single_request(messages)
        evidence = _evidence_text(messages)
        answer: dict[str, Any] = {}
        for attempt in range(self.settings.max_retries):
            answer = writer.structured(history, ANSWER_SCHEMA, max_tokens=1400)
            problems = text_problems(answer.get("rationale", ""), evidence, known, may_wait)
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
                    "already provided above" if signature in seen else toolbox.run(name, arguments)
                )
                seen.add(signature)
                trace["steps"].append(
                    {"tool": name, "arguments": arguments, "result": result[:600]}
                )
                messages.append({"role": "tool", "tool_name": name, "content": result})


def _evidence_text(messages: list[Message]) -> str:
    """Only what was looked up or calculated: never the model's own words or prompt examples."""
    return "\n".join(str(m.get("content", "")) for m in messages if m["role"] in ("user", "tool"))


def _as_single_request(messages: list[Message]) -> list[Message]:
    """Restate the gathered evidence as one request, so any model can write from it."""
    evidence = "\n\n".join(
        f"[{m['tool_name']}] {m['content']}" for m in messages if m["role"] == "tool"
    )
    extra = f"\n\nMore evidence:\n{evidence}" if evidence else ""
    body = f"{messages[1]['content']}{extra}\n\n{prompt('final_answer')}"
    return [messages[0], {"role": "user", "content": body}]
