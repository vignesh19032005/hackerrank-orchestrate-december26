"""Let the model read free text, then check every extracted value against that text."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.db import Request
from agent.llm import OllamaClient

PROMPTS = Path(__file__).resolve().parent / "prompts"


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8")


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties)}


_NUMBER, _BOOL, _TEXT = {"type": "number"}, {"type": "boolean"}, {"type": "string"}
_TEXTS = {"type": "array", "items": _TEXT}

QUESTION_SCHEMA = _object(
    {
        "unit_value_by_ad": {"type": "array", "items": _object({"ad_id": _TEXT, "usd": _NUMBER})},
        "shared_cap": _object({"amount_usd": _NUMBER, "ad_ids": _TEXTS}),
        "min_outcomes": {"type": "integer"},
        "whole_booking_only": _BOOL,
        "required_creative": _TEXT,
        "required_creative_quote": _TEXT,
        "wants_test_proposal": _BOOL,
        "required_computations": _TEXTS,
        "audit": _object(
            {
                "variant": _TEXT,
                "known_failures": _NUMBER,
                "unresolved": _NUMBER,
                "cohort": _NUMBER,
            }
        ),
        "result_needed_by": _TEXT,
        "quoted_test": _object({"media_per_arm_usd": _NUMBER, "setup_fee_usd": _NUMBER}),
    }
)

TEST_FIELDS = (
    "media_per_arm_usd",
    "setup_fee_usd",
    "recipients_per_arm",
    "available_per_arm",
    "daily_per_arm",
    "review_days",
)

NOTE_SCHEMA = _object(
    {
        "contribution_usd": _NUMBER,
        "full_block": _BOOL,
        "creative_requirement": _TEXT,
        "test_terms": _object({**{name: _NUMBER for name in TEST_FIELDS}, "start_date": _TEXT}),
    }
)


@dataclass
class QuestionRules:
    unit_value_by_ad: dict[str, float] = field(default_factory=dict)
    shared_cap_usd: float | None = None
    shared_cap_ads: set[str] = field(default_factory=set)
    min_outcomes: int = 0
    whole_booking_only: bool = False
    required_creative: str = ""
    wants_test_proposal: bool = False
    required_computations: list[str] = field(default_factory=list)
    audit: dict[str, Any] = field(default_factory=dict)
    result_needed_by: str = ""
    test_media_per_arm_usd: float = 0.0
    test_setup_fee_usd: float = 0.0


_CREATIVE_WORD = re.compile(
    r"\b(creatives?|ads?|videos?|images?|copy|covers?|shots?|renders?|visuals?|cuts?|stills?|"
    r"editions?|button|headline|opening|artwork)\b",
    re.IGNORECASE,
)


_ASKING = re.compile(
    r"^\s*(say|tell|explain|decide|what|which|how|can|could|should|would|will|does|is|are)\b",
    re.IGNORECASE,
)


_OBLIGATION = re.compile(
    r"\b(must|requires?|required|only|approv\w*|clearance|sign-off|signed|reserv\w*|"
    r"show\w*|display\w*|visible)\b",
    re.IGNORECASE,
)
_WHOLE_BOOKING = re.compile(
    r"all-or-nothing|full[- ]budget|indivisible|\bblocks?\b|partial placement|"
    r"complete booking|one complete|signed (block|quote|amount)",
    re.IGNORECASE,
)
_AD_ID = re.compile(r"ad_\d+")


def _states_a_rule(sentence: str) -> bool:
    """A rule is a statement about creative, not a question or something we are asked to say."""
    asking = sentence.rstrip().endswith("?") or _ASKING.match(sentence)
    if asking or not _OBLIGATION.search(sentence):
        return False
    return bool(_CREATIVE_WORD.search(sentence))


def stated(value: float, text: str) -> bool:
    """True if the number literally appears in the source text."""
    forms = {f"{value:g}", f"{value:.2f}"}
    return any(form in text.replace(",", "") for form in forms)


def check_question_rules(raw: dict[str, Any], question: str) -> QuestionRules:
    """Drop anything the text does not support, so an invented value cannot move money."""
    rules = QuestionRules(
        whole_booking_only=bool(raw.get("whole_booking_only"))
        and bool(_WHOLE_BOOKING.search(question)),
        wants_test_proposal=bool(raw.get("wants_test_proposal")),
        required_computations=[str(x) for x in raw.get("required_computations", [])],
        result_needed_by=str(raw.get("result_needed_by", "")).strip(),
    )
    quote = str(raw.get("required_creative_quote", "")).strip()
    if quote and quote in question and _states_a_rule(quote):
        rules.required_creative = str(raw.get("required_creative", "")).strip()
    quoted = raw.get("quoted_test") or {}
    media = float(quoted.get("media_per_arm_usd") or 0)
    fee = float(quoted.get("setup_fee_usd") or 0)
    if media and stated(media, question):
        rules.test_media_per_arm_usd = media
        rules.test_setup_fee_usd = fee if fee and stated(fee, question) else 0.0
    audit = raw.get("audit") or {}
    cohort = float(audit.get("cohort") or 0)
    if cohort and stated(cohort, question) and audit.get("variant"):
        rules.audit = audit
    for item in raw.get("unit_value_by_ad", []):
        if item["ad_id"] in question and stated(item["usd"], question):
            rules.unit_value_by_ad[item["ad_id"]] = float(item["usd"])
    cap = raw.get("shared_cap") or {}
    ads = {a for a in cap.get("ad_ids", []) if _AD_ID.fullmatch(a) and a in question}
    amount = float(cap.get("amount_usd") or 0)
    if ads and amount and stated(amount, question):
        rules.shared_cap_usd, rules.shared_cap_ads = amount, ads
    minimum = int(raw.get("min_outcomes") or 0)
    if minimum > 1 and stated(minimum, question):
        rules.min_outcomes = minimum
    return rules


def read_question(llm: OllamaClient, request: Request) -> QuestionRules:
    raw = llm.structured(
        [
            {"role": "system", "content": prompt("question_rules")},
            {
                "role": "user",
                "content": (
                    f"Decision date: {request.as_of}\n"
                    f"Numeric limit handled elsewhere: {request.secondary_metric}\n"
                    f"<request>{request.question}</request>"
                ),
            },
        ],
        QUESTION_SCHEMA,
        max_tokens=600,
    )
    return check_question_rules(raw, request.question)


@dataclass
class NoteRules:
    contribution_usd: float | None = None
    full_block: bool = False
    creative_requirement: str = ""
    text: str = ""  # the note as written
    test_terms: dict[str, Any] = field(default_factory=dict)


def read_note(llm: OllamaClient, note: str) -> NoteRules:
    """Interpret one limit note. Identical notes hit the cache."""
    raw = llm.structured(
        [
            {"role": "system", "content": prompt("note_rules")},
            {"role": "user", "content": f"<note>{note}</note>"},
        ],
        NOTE_SCHEMA,
        max_tokens=500,
    )
    rules = NoteRules(
        full_block=bool(raw.get("full_block")),
        creative_requirement=str(raw.get("creative_requirement", "")).strip(),
        text=note,
    )
    value = float(raw.get("contribution_usd") or 0)
    if value and stated(value, note):
        rules.contribution_usd = value
    terms = raw.get("test_terms") or {}
    media = float(terms.get("media_per_arm_usd") or 0)
    if media and stated(media, note):
        rules.test_terms = terms
    return rules
