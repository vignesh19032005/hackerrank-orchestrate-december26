"""Read-only access to the dataset, filtered to what was known at the decision date."""

from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

Row = dict[str, Any]


@dataclass(frozen=True)
class Request:
    """One row of the marketing requests file."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


def _optional_float(text: str) -> float | None:
    return float(text) if text.strip() else None


def load_requests(path: Path) -> list[Request]:
    """Parse a requests CSV into typed records."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            Request(
                case_id=r["case_id"],
                campaign_id=r["campaign_id"],
                question=r["question"],
                as_of=r["as_of"],
                decision_deadline=r["decision_deadline"],
                budget_usd=float(r["budget_usd"]),
                objective=r["objective"],
                success_event=r["success_event"],
                outcome_value_usd=_optional_float(r["outcome_value_usd"]),
                incentive_cost_usd=_optional_float(r["incentive_cost_usd"]),
                secondary_metric=r["secondary_metric"],
                secondary_operator=r["secondary_operator"],
                secondary_limit_pct=float(r["secondary_limit_pct"]),
            )
            for r in csv.DictReader(handle)
        ]


class Dataset:
    """All tables, indexed once. Every accessor takes `as_of` and hides later records."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def _query(self, database: str, sql: str) -> list[Row]:
        uri = f"{(self.data_dir / f'{database}.sqlite').resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in connection.execute(sql)]
        finally:
            connection.close()

    def _grouped(self, database: str, table: str, key: str, order: str) -> dict[str, list[Row]]:
        grouped: dict[str, list[Row]] = defaultdict(list)
        for row in self._query(database, f"SELECT * FROM {table} ORDER BY {order}"):
            grouped[row[key]].append(row)
        return grouped

    @cached_property
    def ads(self) -> dict[str, Row]:
        return {r["ad_id"]: r for r in self._query("ads", "SELECT * FROM ads ORDER BY ad_id")}

    @cached_property
    def _scopes_by_case(self) -> dict[str, list[Row]]:
        return self._grouped("case_scopes", "case_scopes", "case_id", "scope_id")

    @cached_property
    def _deliveries_by_scope(self) -> dict[str, list[Row]]:
        return self._grouped("delivery_report", "delivery_report", "scope_id", "delivery_id")

    @cached_property
    def _outcomes(self) -> dict[str, list[Row]]:
        return self._grouped(
            "outcome_reports", "outcome_reports", "delivery_id", "reported_on, report_id"
        )

    @cached_property
    def _secondary(self) -> dict[str, list[Row]]:
        return self._grouped(
            "secondary_reports", "secondary_reports", "delivery_id", "reported_on, report_id"
        )

    @cached_property
    def _limits(self) -> dict[str, list[Row]]:
        return self._grouped(
            "ad_limits", "ad_limits", "scope_id", "effective_on, reported_on, limit_id"
        )

    @cached_property
    def _segments(self) -> dict[str, list[Row]]:
        return self._grouped(
            "video_segment_metrics",
            "video_segment_metrics",
            "delivery_id",
            "segment_start_ms, segment_report_id",
        )

    @cached_property
    def _tests(self) -> dict[str, list[Row]]:
        return self._grouped("ab_tests", "ab_tests", "delivery_id", "comparison_id, arm_id")

    @cached_property
    def _deliveries_by_id(self) -> dict[str, Row]:
        rows = self._query("delivery_report", "SELECT * FROM delivery_report")
        return {r["delivery_id"]: r for r in rows}

    def delivery(self, delivery_id: str, as_of: str) -> Row | None:
        """One delivery of any scope, if it had run by the decision date."""
        row = self._deliveries_by_id.get(delivery_id)
        return row if row and row["delivery_date"] <= as_of else None

    def brief(self, campaign_id: str) -> str:
        """Return the campaign brief whose header names this campaign."""
        for path in sorted((self.data_dir / "campaign_briefs").glob("*.md")):
            text = path.read_text(encoding="utf-8")
            if f"`{campaign_id}`" in text:
                return text
        raise KeyError(f"no brief for {campaign_id}")

    def scopes(self, case_id: str) -> list[Row]:
        return self._scopes_by_case.get(case_id, [])

    def deliveries(self, scope_id: str, as_of: str) -> list[Row]:
        rows = self._deliveries_by_scope.get(scope_id, [])
        return [r for r in rows if r["delivery_date"] <= as_of]

    def outcome(self, delivery_id: str, event: str, as_of: str) -> Row | None:
        """Latest snapshot of one event that had been reported by `as_of`."""
        visible = [
            r
            for r in self._outcomes.get(delivery_id, [])
            if r["event"] == event and r["reported_on"] <= as_of
        ]
        return visible[-1] if visible else None

    def funnel(self, delivery_id: str, as_of: str) -> list[Row]:
        rows = self._outcomes.get(delivery_id, [])
        return [r for r in rows if r["reported_on"] <= as_of]

    def secondary(self, delivery_id: str, metric: str, as_of: str) -> Row | None:
        visible = [
            r
            for r in self._secondary.get(delivery_id, [])
            if r["metric"] == metric and r["reported_on"] <= as_of
        ]
        return visible[-1] if visible else None

    def limits(self, scope_id: str, as_of: str) -> list[Row]:
        """Limit rows that were both reported and in force by `as_of`, oldest first."""
        return [
            r
            for r in self._limits.get(scope_id, [])
            if r["reported_on"] <= as_of and r["effective_on"] <= as_of
        ]

    def segments(self, delivery_id: str, as_of: str) -> list[Row]:
        return [r for r in self._segments.get(delivery_id, []) if r["reported_on"] <= as_of]

    def played(self, ad_id: str, scope_ids: set[str], as_of: str) -> tuple[float, float] | None:
        """The part of a video, in seconds, that this ad's deliveries in these scopes played."""
        spans = [
            (s["segment_start_ms"] / 1000, s["segment_end_ms"] / 1000)
            for scope in scope_ids
            for row in self.deliveries(scope, as_of)
            if row["ad_id"] == ad_id
            for s in self.segments(row["delivery_id"], as_of)
        ]
        return (min(a for a, _ in spans), max(b for _, b in spans)) if spans else None

    def tests(self, delivery_id: str, as_of: str) -> list[Row]:
        return [r for r in self._tests.get(delivery_id, []) if r["reported_on"] <= as_of]
