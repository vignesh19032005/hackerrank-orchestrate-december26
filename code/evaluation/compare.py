"""Compare the numeric engine with the worked sample plans."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.allocate import Terms, allocate
from agent.db import Dataset, Request, load_requests
from agent.metrics import candidates
from agent.output import allocation_record, metric_record
from config import SETTINGS


def _key(record: dict) -> tuple[str, str]:
    return record["ad_variant_id"], record["scope"]["scope_id"]


def check_case(data: Dataset, request: Request, expected: dict[str, str]) -> dict[str, Any]:
    """Score allocation and metric agreement for one sample."""
    options = candidates(data, request)
    terms = Terms()
    plan = [allocation_record(a) for a in allocate(data, request, terms, options)]
    want = {_key(r): r["allocation_usd"] for r in json.loads(expected["allocations_json"])}
    got = {_key(r): r["allocation_usd"] for r in plan}
    ours = {_key(r): r for r in (metric_record(request, terms, c) for c in options)}
    total = matched = 0
    for row in json.loads(expected["decision_metrics_json"]):
        mine = ours.get(_key(row))
        for part in ("primary", "secondary"):
            total += 1
            if mine and _close(mine[part]["value"], row[part]["value"]):
                matched += 1
    return {"allocation_ok": want == got, "want": want, "got": got, "metrics": (matched, total)}


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= 0.02


def score_csv(path: Path, expected: dict[str, dict[str, str]]) -> None:
    """Allocation agreement between a generated CSV and the worked plans."""
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["case_id"] in expected]
    right = 0
    for row in rows:
        want = json.loads(expected[row["case_id"]]["allocations_json"])
        got = json.loads(row["allocations_json"])
        a = {_key(r): r["allocation_usd"] for r in want}
        b = {_key(r): r["allocation_usd"] for r in got}
        right += a == b
        if a != b:
            print(f"{row['case_id']} want {a}\n{' ' * len(row['case_id'])} got  {b}")
    print(f"agent allocation exact: {right}/{len(rows)}")


def main() -> None:
    data = Dataset(SETTINGS.data_dir)
    requests = load_requests(SETTINGS.data_dir / "sample_marketing_requests.csv")
    with (SETTINGS.data_dir / "sample_output.csv").open(encoding="utf-8", newline="") as handle:
        expected = {r["case_id"]: r for r in csv.DictReader(handle)}
    if len(sys.argv) > 1:
        score_csv(Path(sys.argv[1]), expected)
        return
    right = matched = total = 0
    for request in requests:
        result = check_case(data, request, expected[request.case_id])
        right += bool(result["allocation_ok"])
        m, t = result["metrics"]
        matched, total = matched + m, total + t
        if not result["allocation_ok"] or m != t:
            print(
                f"{request.case_id} metrics {m}/{t} alloc_ok={result['allocation_ok']}\n"
                f"   want {result['want']}\n   got  {result['got']}\n"
                f"   Q: {request.question[:200]}"
            )
    print(f"allocation exact: {right}/{len(requests)}   metric values: {matched}/{total}")


if __name__ == "__main__":
    main()
