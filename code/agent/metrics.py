"""Exact numbers for every ad and scope. No model output is used here."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent.db import Dataset, Request, Row

CONFIRMED, PENDING, UNAVAILABLE = "confirmed", "pending", "unavailable"


@dataclass
class Candidate:
    """Pooled history of one ad in one eligible scope."""

    ad_id: str
    scope: Row
    spend_usd: float = 0.0
    outcomes: int | None = None
    outcome_status: str = UNAVAILABLE
    numerator: int | None = None
    denominator: int | None = None
    secondary_status: str = UNAVAILABLE
    delivery_ids: list[str] = field(default_factory=list)
    report_ids: list[str] = field(default_factory=list)

    @property
    def scope_id(self) -> str:
        return str(self.scope["scope_id"])

    @property
    def rate_pct(self) -> float | None:
        if self.numerator is None or not self.denominator:
            return None
        return round(100 * self.numerator / self.denominator, 2)

    def meets_limit(self, request: Request) -> bool | None:
        """Compare raw counts, so rounding cannot flip a pass into a fail."""
        if self.numerator is None or not self.denominator:
            return None
        scaled = 100 * self.numerator
        bound = request.secondary_limit_pct * self.denominator
        if request.secondary_operator == "<=":
            return scaled <= bound + 1e-9
        return scaled >= bound - 1e-9

    def net_value(self, unit_value: float | None, incentive: float) -> float | None:
        if self.outcomes is None or unit_value is None:
            return None
        return round(self.outcomes * (unit_value - incentive) - self.spend_usd, 2)

    def cost_per_outcome(self) -> float | None:
        if not self.outcomes:
            return None
        return round(self.spend_usd / self.outcomes, 2)


def _pool(rows: list[Row | None], column: str) -> tuple[int | None, str]:
    """Add counts across deliveries. One missing or waiting part spoils the total."""
    if not rows or any(r is None for r in rows):
        return None, UNAVAILABLE
    present = [r for r in rows if r is not None]
    if any(r[column] is None for r in present):
        waiting = any(r["settles_on"] for r in present)
        return None, PENDING if waiting else UNAVAILABLE
    return sum(int(r[column]) for r in present), CONFIRMED


def build_candidate(data: Dataset, request: Request, scope: Row, rows: list[Row]) -> Candidate:
    """Pool every visible delivery of one ad in one scope."""
    candidate = Candidate(ad_id=rows[0]["ad_id"], scope=scope)
    candidate.delivery_ids = [r["delivery_id"] for r in rows]
    candidate.spend_usd = round(sum(r["spend_usd"] for r in rows), 2)
    outcomes = [
        data.outcome(d, request.success_event, request.as_of) for d in candidate.delivery_ids
    ]
    checks = [
        data.secondary(d, request.secondary_metric, request.as_of) for d in candidate.delivery_ids
    ]
    candidate.outcomes, candidate.outcome_status = _pool(outcomes, "count")
    candidate.numerator, candidate.secondary_status = _pool(checks, "numerator")
    candidate.denominator, _ = _pool(checks, "denominator")
    candidate.report_ids = [r["report_id"] for r in [*outcomes, *checks] if r is not None]
    return candidate


def candidates(data: Dataset, request: Request) -> list[Candidate]:
    """One candidate per ad that actually ran in an eligible scope of this case."""
    found: list[Candidate] = []
    for scope in data.scopes(request.case_id):
        if not scope["eligible"]:
            continue
        by_ad: dict[str, list[Row]] = {}
        for delivery in data.deliveries(scope["scope_id"], request.as_of):
            by_ad.setdefault(delivery["ad_id"], []).append(delivery)
        found.extend(build_candidate(data, request, scope, rows) for rows in by_ad.values())
    return found
