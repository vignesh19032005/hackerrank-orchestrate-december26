"""A second model reads the explanation. The writer fixes it only if the facts agree."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from agent.interpret import prompt
from agent.llm import Message, ModelError, OllamaClient
from agent.verify import MIN_RATIONALE_CHARS, text_problems

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "answers_request": {"type": "boolean"},
        "claims_supported": {"type": "boolean"},
        "problem": {"type": "string"},
    },
    "required": ["answers_request", "claims_supported", "problem"],
}
MAX_FACT_CHARS = 16000


def objection(reviewer: OllamaClient, facts: str, explanation: str) -> str:
    """The reviewer's complaint, or an empty string when it has none."""
    content = (
        f"<facts>\n{facts[:MAX_FACT_CHARS]}\n</facts>\n<explanation>{explanation}</explanation>"
    )
    opinion = reviewer.structured(
        [{"role": "system", "content": prompt("judge")}, {"role": "user", "content": content}],
        REVIEW_SCHEMA,
        max_tokens=250,
    )
    if opinion.get("answers_request") and opinion.get("claims_supported"):
        return ""
    return str(opinion.get("problem", "")).strip()


def revise(
    reviewer: OllamaClient,
    writer: OllamaClient,
    history: list[Message],
    answer: dict[str, Any],
    finished: Callable[[str], str],
    evidence: str,
    known: set[str],
    may_wait: bool,
    schema: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """One rewrite, kept only if it passes the code checks and then satisfies the reviewer."""
    original = str(answer.get("rationale", ""))
    step: dict[str, Any] = {"tool": "review_answer", "model": reviewer.model, "changed": False}
    try:
        complaint = objection(reviewer, evidence, finished(original))
        step["objection"] = complaint
        if not complaint:
            return original, step
        request = prompt("revise").replace("{complaint}", complaint)
        messages = [
            *history,
            {"role": "assistant", "content": json.dumps(answer)},
            {"role": "user", "content": request},
        ]
        rewritten = str(writer.structured(messages, schema, max_tokens=1400).get("rationale", ""))
        rewritten = rewritten.strip()
        usable = (
            len(rewritten) >= MIN_RATIONALE_CHARS
            and rewritten != original
            and not text_problems(rewritten, evidence, known, may_wait)
        )
        if usable and not objection(reviewer, evidence, finished(rewritten)):
            step["changed"] = True
            return rewritten, step
    except ModelError as error:
        step["error"] = str(error)[:200]
    return original, step
