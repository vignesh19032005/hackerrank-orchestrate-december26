"""State the finished test and the footage that ran, when the request asks. All code."""

from __future__ import annotations

import re
from typing import Any

from agent.allocate import Allocation
from agent.db import Dataset, Request

_ASKS_ARMS = re.compile(r"\bboth (completed )?arms\b|\bwhat actually changed\b", re.I)
_ASKS_MOMENT = re.compile(r"\btimestamp\b", re.I)
_ARM = re.compile(r"\barm_\d+ \((ad_\d+)\)")
_FIELD = re.compile(r"\b[a-z]+(?:_[a-z0-9]*[a-z][a-z0-9]*)+\b")


def completed_sentence(
    data: Dataset,
    request: Request,
    plan: list[Allocation],
    comparisons: list[dict[str, Any]],
) -> str:
    """Both arms and what differed, then the seconds of each funded video that were served."""
    parts = []
    done = next((c for c in comparisons if c.get("status") == "analyzed"), None)
    if done and _ASKS_ARMS.search(request.question):
        finding = _ARM.sub(r"\1", str(done["finding"])).rstrip(". ")
        finding = _FIELD.sub(lambda m: m.group(0).replace("_", " "), finding)
        changed = _difference(data, request, done)
        parts.append(f"Completed test {done['comparison_id']}: {finding}.")
        if changed:
            parts.append(f"What differed: {changed}.")
    if _ASKS_MOMENT.search(request.question):
        parts += _served(data, request, plan)
    return " ".join(parts)


def _difference(data: Dataset, request: Request, done: dict[str, Any]) -> str:
    """The catalog differences, or else the different seconds each arm was served."""
    named = [str(v).rstrip(". ") for v in done.get("varied", [])]
    if named and not any("presentation" in v for v in named):
        return "; ".join(named)
    scopes = {s["scope_id"] for s in data.scopes(request.case_id)}
    ads = _ARM.findall(str(done["finding"]))
    spans = {ad: data.played(ad, scopes, request.as_of) for ad in ads}
    if len(set(spans.values())) < 2 or None in spans.values():
        return ""
    shown = [f"{ad} {span[0]:g}s to {span[1]:g}s" for ad, span in spans.items() if span]
    return f"the served part of the video ({', '.join(shown)})"


def _served(data: Dataset, request: Request, plan: list[Allocation]) -> list[str]:
    lines = []
    for item in plan:
        span = data.played(item.ad_id, {item.scope_id}, request.as_of)
        if span:
            start, end = span
            lines.append(f"Cleared to run: {item.ad_id}, served from {start:g}s to {end:g}s.")
    return lines
