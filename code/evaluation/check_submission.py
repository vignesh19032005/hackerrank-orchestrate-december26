"""Check every submission rule we can check by code, then optionally build code.zip.

Usage: python code/evaluation/check_submission.py [--package]
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.db import Dataset, Request, load_requests
from agent.output import COLUMNS
from config import CODE_DIR, SETTINGS
from evaluation.checks import JSON_COLUMNS, row_problems

EVAL_DIR = CODE_DIR / "evaluation"
SKIP_DIRS = {".cache", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache"}
SKIP_FILES = {".env", ".cache.run.log", "evaluation_samples.md"}
SECRET = re.compile(
    r"sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z_-]{30,}"
)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.(?:com|in|org|net)\b")
MAX_FUNCTION_LINES = 60

Result = tuple[str, list[str]]


def shipped_files() -> list[Path]:
    return sorted(
        path
        for path in CODE_DIR.rglob("*")
        if path.is_file()
        and not SKIP_DIRS.intersection(path.relative_to(CODE_DIR).parts)
        and path.name not in SKIP_FILES
        and path.suffix not in {".pyc", ".log", ".zip"}
    )


def csv_shape(requests: list[Request]) -> list[str]:
    raw = SETTINGS.output_path.read_bytes()
    problems = ["file has CR line endings"] if b"\r" in raw else []
    lines = raw.decode("utf-8").splitlines()
    rows = list(csv.DictReader(lines))
    if not lines or lines[0] != ",".join(COLUMNS):
        problems.append("header does not match the contract")
    ids = [r["case_id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != {r.case_id for r in requests}:
        problems.append(f"case IDs differ from the request file ({len(ids)} rows)")
    for row in rows:
        for column in JSON_COLUMNS:
            value = row[column]
            compact = json.dumps(json.loads(value), ensure_ascii=False, separators=(",", ":"))
            if value != compact:
                problems.append(f"{row['case_id']}: {column} is not compact JSON")
    return problems


def csv_rules(requests: list[Request]) -> list[str]:
    data = Dataset(SETTINGS.data_dir)
    with SETTINGS.output_path.open(encoding="utf-8", newline="") as handle:
        rows = {r["case_id"]: r for r in csv.DictReader(handle)}
    problems = []
    for request in requests:
        row = rows.get(request.case_id)
        if row is None:
            continue
        found = [p for group in row_problems(data, request, row).values() for p in group]
        problems += [f"{request.case_id}: {p}" for p in found]
    return problems


def reports(requests: list[Request]) -> list[str]:
    problems = []
    evaluation = (EVAL_DIR / "evaluation.md").read_text(encoding="utf-8")
    verdicts = set(re.findall(r"^\| (case_\d+) \| (?:PASS|REVIEW|FAIL) \|", evaluation, re.M))
    wanted = {r.case_id for r in requests}
    if verdicts != wanted:
        problems.append(f"evaluation.md has {len(verdicts)} of {len(wanted)} verdicts")
    traces = {p.stem for p in SETTINGS.trace_dir.glob("*.json")}
    if traces != wanted:
        problems.append(f"traces: {len(traces & wanted)} of {len(wanted)}, "
                        f"{len(traces - wanted)} unexpected")
    if "total" not in (EVAL_DIR / "usage_report.md").read_text(encoding="utf-8"):
        problems.append("usage_report.md has no totals")
    stats = json.loads((EVAL_DIR / "run_stats.json").read_text(encoding="utf-8"))
    if stats["requests"] != len(requests):
        problems.append("run_stats.json is not from a full run")
    return problems


def secrets_and_identity(requests: list[Request]) -> list[str]:
    problems = []
    for path in shipped_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        name = path.relative_to(CODE_DIR).as_posix()
        if SECRET.search(text):
            problems.append(f"{name} may contain a key")
        if EMAIL.search(text):
            problems.append(f"{name} contains an email address")
        if str(Path.home()).lower() in text.lower():
            problems.append(f"{name} contains a home folder path")
    return problems


def no_case_answers(requests: list[Request]) -> list[str]:
    """Agent code must not branch on particular requests."""
    sources = [*(CODE_DIR / "agent").rglob("*.py"), CODE_DIR / "main.py", CODE_DIR / "config.py"]
    return [
        f"{p.name} names a case ID"
        for p in sources
        if re.search(r"case_\d+", p.read_text(encoding="utf-8"))
    ]


def function_sizes(requests: list[Request]) -> list[str]:
    problems = []
    for path in CODE_DIR.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef):
                size = (node.end_lineno or node.lineno) - node.lineno + 1
                if size > MAX_FUNCTION_LINES:
                    problems.append(f"{path.name}:{node.name} is {size} lines")
    return problems


def tooling(requests: list[Request]) -> list[str]:
    problems = []
    for command in (["ruff", "check", "."], ["mypy", "."], ["pytest", "-q"]):
        run = subprocess.run(
            [sys.executable, "-m", *command], cwd=CODE_DIR, capture_output=True, text=True
        )
        if run.returncode:
            problems.append(f"{command[0]} failed: {run.stdout[-400:]}")
    return problems


CHECKS = {
    "output.csv shape": csv_shape,
    "budget, caps, eligibility, limit, citations": csv_rules,
    "verdicts, traces, usage report": reports,
    "no keys, email or home paths": secrets_and_identity,
    "no case-specific code": no_case_answers,
    "function size": function_sizes,
    "lint, types, tests": tooling,
}


def run_checks() -> list[Result]:
    requests = load_requests(SETTINGS.data_dir / "marketing_requests.csv")
    results = []
    for name, check in CHECKS.items():
        try:
            found = check(requests)
        except (OSError, KeyError, ValueError) as error:
            found = [f"could not run: {error}"]
        results.append((name, found))
    return results


def package() -> Path:
    target = CODE_DIR.parent / "code.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in shipped_files():
            archive.write(path, path.relative_to(CODE_DIR).as_posix())
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="build code.zip if all pass")
    args = parser.parse_args()
    results = run_checks()
    for name, problems in results:
        print(f"{'PASS' if not problems else 'FAIL'}  {name}")
        for problem in problems[:8]:
            print(f"      {problem}")
    if any(problems for _, problems in results):
        sys.exit(1)
    if args.package:
        print(f"built {package()}")


if __name__ == "__main__":
    main()
