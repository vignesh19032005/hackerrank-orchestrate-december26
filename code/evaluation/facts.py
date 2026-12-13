"""Everything the judge may hold the explanation against, rebuilt from the data and the trace."""

from __future__ import annotations

import json

from agent.allocate import Allocation, current_limit
from agent.answers import asked_figures, computed_shares
from agent.db import Dataset, Request
from agent.metrics import candidates
from config import SETTINGS


def _limit_lines(data: Dataset, request: Request) -> list[str]:
    lines = [
        f"{s['scope_id']}: {s['region']}, eligible={bool(s['eligible'])}, cap {s['max_spend_usd']}"
        for s in data.scopes(request.case_id)
    ]
    for option in candidates(data, request):
        limit = current_limit(data, option, request.as_of)
        if limit:
            lines.append(
                f"{option.ad_id} in {option.scope_id} approval: spend limit "
                f"{limit['max_spend_usd']}, remaining units {limit['remaining_capacity']}. "
                f"{limit['reason']}"
            )
    return lines


def _trace_lines(case_id: str) -> list[str]:
    """Placement verdicts, test pricing and the creatives that were looked at."""
    path = SETTINGS.trace_dir / f"{case_id}.json"
    if not path.exists():
        return []
    lines = []
    for step in json.loads(path.read_text(encoding="utf-8"))["steps"]:
        if step["tool"] == "match_creative":
            verdicts = {
                k: f"{v['satisfies']} ({v.get('reason', '')})" for k, v in step["result"].items()
            }
            lines.append(f"Placement rule '{step['requirement']}' met by ad: {verdicts}")
        elif step["tool"] == "inspect_creative":
            lines.append(f"Creative seen: {step['result']}")
    return lines


def _playback_lines(data: Dataset, request: Request) -> list[str]:
    """Which seconds of each video ran, straight from the playback records."""
    lines = []
    for option in candidates(data, request):
        span = data.played(option.ad_id, {option.scope_id}, request.as_of)
        if span:
            lines.append(
                f"Playback records: {option.ad_id} in {option.scope_id} was served from "
                f"{span[0]:g}s to {span[1]:g}s of its video."
            )
    return lines


def judge_facts(data: Dataset, request: Request, row: dict[str, str]) -> str:
    refs = json.loads(row["evidence_refs_json"])
    lines = _limit_lines(data, request) + _playback_lines(data, request)
    lines += _trace_lines(request.case_id)
    plan = [
        Allocation(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"])
        for a in json.loads(row["allocations_json"])
    ]
    options = candidates(data, request)
    lines += asked_figures(data, request, options, plan)
    lines += computed_shares(data, request, options)
    lines += [f"{r['source_id']}: {r['detail']}" for r in refs]
    return "\n".join(lines)
