"""Run the agent on a requests file and write output.csv.

Usage: python code/main.py [--samples] [--case ID ...] [--limit N] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.db import Dataset, load_requests
from agent.llm import OllamaClient
from agent.loop import CampaignAgent
from agent.output import write_csv
from config import CODE_DIR, SETTINGS
from evaluation.report import save_run_stats

log = logging.getLogger("campaign-agent")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true", help="run the worked sample requests")
    parser.add_argument("--case", nargs="*", help="only these case IDs")
    parser.add_argument("--limit", type=int, help="stop after N requests")
    parser.add_argument("--output", type=Path, help="where to write the CSV")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    name = "sample_marketing_requests.csv" if args.samples else "marketing_requests.csv"
    requests = load_requests(SETTINGS.data_dir / name)
    if args.case:
        requests = [r for r in requests if r.case_id in set(args.case)]
    requests = requests[: args.limit]
    partial = bool(args.samples or args.case or args.limit)
    default = SETTINGS.cache_dir / "partial_output.csv" if partial else SETTINGS.output_path
    output = args.output or default
    llm = OllamaClient(SETTINGS)
    agent = CampaignAgent(Dataset(SETTINGS.data_dir), llm, SETTINGS)
    SETTINGS.trace_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.monotonic()
    for index, request in enumerate(requests, 1):
        try:
            row, trace = agent.run(request)
        except Exception as error:  # one bad case must not end the whole run
            log.exception("%s failed", request.case_id)
            row, trace = agent.fallback(request, repr(error))
        rows.append(row)
        (SETTINGS.trace_dir / f"{request.case_id}.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        log.info(
            "%s/%s %s degraded=%s elapsed=%.0fs",
            index,
            len(requests),
            request.case_id,
            len(trace["degraded"]),
            time.monotonic() - started,
        )
    write_csv(output, rows)
    if not partial:
        save_run_stats(CODE_DIR / "evaluation", llm.model, llm.usage, len(rows))
    log.info("wrote %s rows to %s; model usage %s", len(rows), output, llm.usage)


if __name__ == "__main__":
    main()
