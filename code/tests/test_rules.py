"""Unit tests for the maths, the limits and the guards on model output. No model is needed."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.allocate import Terms, allocate, priority
from agent.db import Dataset, Request
from agent.experiments import decision_rule, held_fixed
from agent.interpret import check_question_rules, stated
from agent.metrics import Candidate, _pool
from agent.verify import text_problems


def request(**changes: object) -> Request:
    values: dict[str, object] = {
        "case_id": "c",
        "campaign_id": "k",
        "question": "q",
        "as_of": "2026-01-10",
        "decision_deadline": "2026-01-12",
        "budget_usd": 100.0,
        "objective": "cost_per_outcome",
        "success_event": "order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 8.0,
    }
    return Request(**{**values, **changes})  # type: ignore[arg-type]


def option(ad: str, spend: float, outcomes: int | None, bad: int | None, cap: float) -> Candidate:
    return Candidate(
        ad_id=ad,
        scope={"scope_id": f"s_{ad}", "eligible": 1, "max_spend_usd": cap},
        spend_usd=spend,
        outcomes=outcomes,
        numerator=bad,
        denominator=None if bad is None else 100,
    )


class NoLimits(Dataset):
    def __init__(self) -> None:
        super().__init__(Path("."))

    def limits(self, scope_id: str, as_of: str) -> list[dict]:
        return []


def test_limit_is_inclusive_and_pending_is_not_a_pass() -> None:
    assert option("a", 10, 1, 8, 50).meets_limit(request()) is True
    assert option("a", 10, 1, 9, 50).meets_limit(request()) is False
    assert option("a", 10, 1, None, 50).meets_limit(request()) is None


def test_waiting_report_is_pending_not_zero() -> None:
    assert _pool([{"count": None, "settles_on": "2026-02-01"}], "count") == (None, "pending")
    assert _pool([{"count": 0, "settles_on": None}], "count") == (0, "confirmed")


def test_cheapest_passing_ad_fills_first_and_caps_hold() -> None:
    options = [
        option("cheap", 10, 10, 1, 60),
        option("dear", 10, 2, 1, 60),
        option("fails", 10, 50, 20, 60),
    ]
    plan = allocate(NoLimits(), request(), Terms(), options)
    assert [(a.ad_id, a.amount_usd) for a in plan] == [("cheap", 60), ("dear", 40)]


def test_shared_cap_is_consumed_across_ads() -> None:
    options = [option("x", 10, 10, 1, 90), option("y", 10, 5, 1, 90)]
    terms = Terms(shared_cap_usd=70, shared_cap_ads={"x", "y"})
    plan = allocate(NoLimits(), request(), terms, options)
    assert sum(a.amount_usd for a in plan) == 70


def test_negative_net_value_is_never_funded() -> None:
    req = request(objective="net_value", outcome_value_usd=2.0, incentive_cost_usd=1.0)
    assert priority(req, Terms(), option("a", 100, 10, 1, 50)) is None


def test_invented_numbers_are_dropped() -> None:
    raw = {
        "shared_cap": {"amount_usd": 500, "ad_ids": ["ad_1"]},
        "min_outcomes": 9,
        "unit_value_by_ad": [{"ad_id": "ad_1", "usd": 7}],
    }
    rules = check_question_rules(raw, "Split the budget for ad_1.")
    assert rules.shared_cap_usd is None
    assert rules.min_outcomes == 0
    assert rules.unit_value_by_ad == {}
    assert stated(1200, "a $1,200 cap")


def test_creative_rule_needs_a_real_creative_sentence() -> None:
    text = "The contract protects traffic from approved posters. The ad must show the logo."
    traffic = {"required_creative": "posters", "required_creative_quote": text[:52]}
    assert check_question_rules(traffic, text).required_creative == ""
    logo = {"required_creative": "logo", "required_creative_quote": "The ad must show the logo."}
    assert check_question_rules(logo, text).required_creative == "logo"


def test_rationale_checks_figures_and_ads() -> None:
    facts = "ad_1 cost 4.15 per outcome, rate 7%"
    good = "Fund ad_1 because it costs $4.15 per outcome and its rate of 7% passes the limit."
    bad = "Fund ad_9 because it costs $2.00 per outcome, well inside the limit the client set."
    assert text_problems(good, facts, {"ad_1"}) == []
    assert len(text_problems(bad, facts, {"ad_1"})) == 2


def test_questions_and_requests_are_not_creative_rules() -> None:
    for text in ("Can the team apply the creative edit in Colorado?", "Say what image must stay."):
        raw = {"required_creative": "edit", "required_creative_quote": text}
        assert check_question_rules(raw, text).required_creative == ""


def test_decision_rule_and_fixed_list_come_from_code() -> None:
    funded = [option("a", 40, 10, 1, 90)]
    rule = decision_rule(request(), funded)
    assert "$4 per order" in rule and "at or below 8%" in rule
    assert "media" not in held_fixed(["video opening"])
    assert "audience" in held_fixed(["video opening"])


def test_booking_wording_alone_makes_no_rule() -> None:
    text = "We can still book ads around the posters. Approve the Houston bookings."
    raw = {
        "required_creative": "posters",
        "required_creative_quote": "We can still book ads around the posters.",
        "whole_booking_only": True,
        "shared_cap": {"amount_usd": 200, "ad_ids": ["Houston"]},
    }
    rules = check_question_rules(raw, text + " Budget 200.")
    assert rules.required_creative == ""
    assert rules.whole_booking_only is False
    assert rules.shared_cap_usd is None
    assert "call to action" not in held_fixed(["button"])
