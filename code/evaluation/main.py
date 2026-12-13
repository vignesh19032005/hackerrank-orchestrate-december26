"""Evaluate an output CSV: one verdict per case, plus the usage report.

Usage: python code/evaluation/main.py [--samples] [--output PATH] [--no-judge]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.db import Dataset, Request, load_requests
from agent.gemini import make_client
from agent.interpret import prompt
from agent.llm import ModelError, OllamaClient, Usage
from config import SETTINGS
from evaluation.checks import row_problems
from evaluation.facts import judge_facts
from evaluation.report import write_evaluation, write_usage

log = logging.getLogger("campaign-eval")

EVAL_DIR = Path(__file__).resolve().parent
JUDGE_MODEL = os.environ.get("CAMPAIGN_JUDGE_MODEL", "qwen3.5:9b")
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "answers_request": {"type": "boolean"},
        "claims_supported": {"type": "boolean"},
        "problem": {"type": "string"},
    },
    "required": ["answers_request", "claims_supported", "problem"],
}
MAX_FACT_CHARS = 16000


def judge(
    llm: OllamaClient, data: Dataset, request: Request, row: dict[str, str]
) -> dict[str, Any]:
    """A second model, not the author, reads the words against the cited facts."""
    facts = judge_facts(data, request, row)[:MAX_FACT_CHARS]
    content = (
        f"<request>{request.question}</request>\n<facts>\n{facts}\n</facts>\n"
        f"<plan>{row['allocations_json']}</plan>\n"
        f"<metrics>{row['decision_metrics_json']}</metrics>\n"
        f"<proposals>{row['creative_recommendations_json']} "
        f"{row['comparisons_json']}</proposals>\n"
        f"<explanation>{row['rationale']}</explanation>"
    )
    try:
        return llm.structured(
            [{"role": "system", "content": prompt("judge")}, {"role": "user", "content": content}],
            JUDGE_SCHEMA,
            max_tokens=250,
        )
    except (ModelError, ValueError, KeyError) as error:
        return {"answers_request": None, "claims_supported": None, "problem": str(error)}


def evaluate(
    data: Dataset,
    requests: list[Request],
    rows: dict[str, dict[str, str]],
    llm: OllamaClient | None,
) -> list[dict[str, Any]]:
    results = []
    for index, request in enumerate(requests, 1):
        row = rows.get(request.case_id)
        if row is None:
            results.append({"case_id": request.case_id, "verdict": "FAIL", "notes": "no row"})
            continue
        problems = row_problems(data, request, row)
        opinion = judge(llm, data, request, row) if llm else None
        results.append({**_verdict(request, problems, opinion), "steps": _steps(request.case_id)})
        if index % 25 == 0:
            log.info("evaluated %s/%s", index, len(requests))
    return results


def _steps(case_id: str) -> str:
    """The agent's tool calls for this case, read from its trace."""
    trace = SETTINGS.trace_dir / f"{case_id}.json"
    if not trace.exists():
        return "no trace"
    record = json.loads(trace.read_text(encoding="utf-8"))
    return " > ".join(step["tool"] for step in record["steps"])


def _verdict(
    request: Request, problems: dict[str, list[str]], opinion: dict[str, Any] | None
) -> dict[str, Any]:
    """A rule breach fails the case. A judge concern only marks it for review."""
    flags = {name: "ok" if not found else "fail" for name, found in problems.items()}
    notes = [item for found in problems.values() for item in found]
    verdict = "FAIL" if notes else "PASS"
    if opinion and not (opinion.get("answers_request") and opinion.get("claims_supported")):
        verdict = "REVIEW" if verdict == "PASS" else verdict
        notes.append(f"judge: {opinion.get('problem') or 'concern without detail'}")
    reason = "; ".join(notes) or "budget, eligibility, caps, limit and citations verified"
    return {"case_id": request.case_id, "verdict": verdict, **flags, "notes": reason}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--output", type=Path, default=SETTINGS.output_path)
    parser.add_argument("--no-judge", action="store_true", help="rule checks only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    name = "sample_marketing_requests.csv" if args.samples else "marketing_requests.csv"
    requests = load_requests(SETTINGS.data_dir / name)
    with args.output.open(encoding="utf-8", newline="") as handle:
        rows = {r["case_id"]: r for r in csv.DictReader(handle)}
    llm = None if args.no_judge else make_client(SETTINGS, JUDGE_MODEL)
    results = evaluate(Dataset(SETTINGS.data_dir), requests, rows, llm)
    target = EVAL_DIR / ("evaluation_samples.md" if args.samples else "evaluation.md")
    write_evaluation(target, results, JUDGE_MODEL if llm else None)
    if not args.samples:
        write_usage(EVAL_DIR, llm.usage if llm else Usage(), JUDGE_MODEL, len(requests))
    failed = sum(r["verdict"] == "FAIL" for r in results)
    log.info("wrote %s: %s cases, %s failed", target, len(results), failed)


if __name__ == "__main__":
    main()
