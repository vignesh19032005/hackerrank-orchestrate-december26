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
        "How to read REVIEW: it is the opinion of a small local model about wording, not a rule",
        "breach. Hand checks of flagged rows found some real wording problems and also some",
        "judge mistakes, such as disputing a correct unallocated amount. Money, caps, limits and",
        "cited records are decided by the rule checks, which do not depend on the judge.",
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


def save_run_stats(folder: Path, roles: list[tuple[str, Any]], requests: int) -> None:
    """Called by the agent run, so the report describes the run that made the CSV."""
    models = [{"role": role, "model": c.model, **asdict(c.usage)} for role, c in roles]
    record = {"requests": requests, "models": models}
    (folder / RUN_STATS).write_text(json.dumps(record, indent=1), encoding="utf-8")


def _row(entry: dict[str, Any]) -> str:
    names = {"gemini": "Google Gemini API", "nim:": "NVIDIA API", "zai:": "Z.ai API"}
    model = entry["model"]
    provider = next((v for k, v in names.items() if model.startswith(k)), "Ollama (local)")
    hosted = provider != "Ollama (local)"
    total = entry["input_tokens"] + entry["output_tokens"]
    cost = "$0.00 (free tier)" if hosted else "$0.00 (own GPU)"
    return (
        f"| {provider} | {entry['model']} | {entry['role']} | {entry['calls']} | "
        f"{entry['input_tokens']} | {entry['output_tokens']} | {total} | {cost} |"
    )


def write_usage(folder: Path, judge: Usage, judge_model: str, requests: int) -> None:
    stats = folder / RUN_STATS
    if not stats.exists():
        raise FileNotFoundError(f"{stats} is missing: run the full agent first")
    run = json.loads(stats.read_text(encoding="utf-8"))
    entries = list(run["models"])
    if judge.calls:
        entries.append({"role": "evaluator judge", "model": judge_model, **asdict(judge)})
    calls = sum(e["calls"] for e in entries)
    tokens_in = sum(e["input_tokens"] for e in entries)
    tokens_out = sum(e["output_tokens"] for e in entries)
    total = tokens_in + tokens_out
    agent_total = sum(e["input_tokens"] + e["output_tokens"] for e in run["models"])
    seconds = sum(e["seconds"] for e in run["models"])
    lines = [
        "# Token usage and cost",
        "",
        f"Final full-dataset run over {run['requests']} requests.",
        "",
        "| provider | model | role | calls | input tokens | output tokens | total | cost |",
        "|---|---|---|---|---|---|---|---|",
        *[_row(entry) for entry in entries],
        f"| all | - | total | {calls} | {tokens_in} | {tokens_out} | {total} | $0.00 |",
        "",
        "| measure | value |",
        "|---|---|",
        f"| Agent run tokens per request | {agent_total / run['requests']:.0f} |",
        f"| All tokens per request | {total / requests:.0f} |",
        f"| Agent run model time | {seconds / 60:.0f} minutes |",
        "| Money paid | $0.00 |",
        "| Money paid per request | $0.00 |",
        "",
        "Local models ran on the participant's own GPU; electricity and hardware are not",
        "priced. Hosted calls used the free tier. Token counts are those reported by each",
        "provider. An identical prompt repeated within the run is answered from the run's own",
        "cache; it is counted here as a call with the original token counts.",
    ]
    if run.get("note"):
        lines += ["", run["note"]]
    (folder / "usage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
