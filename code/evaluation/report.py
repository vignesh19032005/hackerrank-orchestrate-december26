"""Write evaluation.md and usage_report.md from measured results."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent.llm import Usage

RUN_STATS = "run_stats.json"


def write_evaluation(path: Path, results: list[dict[str, Any]], judge_model: str | None) -> None:
    counts = Counter(r["verdict"] for r in results)
    reviewer = f"Wording is reviewed by `{judge_model}`." if judge_model else "No model judge."
    lines = [
        "# Evaluation",
        "",
        "One verdict per scored case. Rule checks read the database directly and do not use the",
        f"allocator. {reviewer}",
        "",
        "- PASS: every rule check passed and the judge raised no concern.",
        "- REVIEW: every rule check passed; the judge questioned the wording.",
        "- FAIL: a rule check failed.",
        "",
        f"Cases: {len(results)}. PASS {counts['PASS']}, REVIEW {counts['REVIEW']}, "
        f"FAIL {counts['FAIL']}.",
        "",
        "| case_id | verdict | evidence | reasoning | decision | reason | agent steps |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        note = str(r.get("notes", "")).replace("|", "/").replace("\n", " ")[:300]
        lines.append(
            f"| {r['case_id']} | {r['verdict']} | {r.get('evidence', '-')} | "
            f"{r.get('reasoning', '-')} | {r.get('decision', '-')} | {note} | "
            f"{r.get('steps', '-')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def save_run_stats(folder: Path, model: str, usage: Usage, requests: int) -> None:
    """Called by the agent run, so the report describes the run that made the CSV."""
    record = {"model": model, "requests": requests, **asdict(usage)}
    (folder / RUN_STATS).write_text(json.dumps(record, indent=1), encoding="utf-8")


def _row(provider: str, model: str, role: str, usage: dict[str, Any]) -> str:
    total = usage["input_tokens"] + usage["output_tokens"]
    return (
        f"| {provider} | {model} | {role} | {usage['calls']} | {usage['input_tokens']} | "
        f"{usage['output_tokens']} | {total} | $0.00 |"
    )


def write_usage(folder: Path, judge: Usage, judge_model: str, requests: int) -> None:
    stats = folder / RUN_STATS
    if not stats.exists():
        raise FileNotFoundError(f"{stats} is missing: run the full agent first")
    run = json.loads(stats.read_text(encoding="utf-8"))
    parts = [("agent", run["model"], run)]
    if judge.calls:
        parts.append(("evaluator judge", judge_model, asdict(judge)))
    calls = sum(p[2]["calls"] for p in parts)
    tokens_in = sum(p[2]["input_tokens"] for p in parts)
    tokens_out = sum(p[2]["output_tokens"] for p in parts)
    total = tokens_in + tokens_out
    agent_total = run["input_tokens"] + run["output_tokens"]
    lines = [
        "# Token usage and cost",
        "",
        f"Final full-dataset run over {run['requests']} requests.",
        "",
        "| provider | model | role | calls | input tokens | output tokens | total | cost |",
        "|---|---|---|---|---|---|---|---|",
        *[_row("Ollama (local)", model, role, usage) for role, model, usage in parts],
        f"| all | - | total | {calls} | {tokens_in} | {tokens_out} | {total} | $0.00 |",
        "",
        "| measure | value |",
        "|---|---|",
        f"| Agent tokens per request | {agent_total / run['requests']:.0f} |",
        f"| All tokens per request | {total / requests:.0f} |",
        f"| Agent model time | {run['seconds'] / 60:.0f} minutes |",
        "| Estimated total API cost | $0.00 |",
        "| Estimated API cost per request | $0.00 |",
        "",
        "Models ran on the participant's own GPU, so no API fee applies. Electricity and",
        "hardware are not priced. Token counts are those reported by Ollama. An identical",
        "prompt repeated within the run is answered from the run's own cache; it is counted",
        "here as a call with the original token counts.",
    ]
    (folder / "usage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
