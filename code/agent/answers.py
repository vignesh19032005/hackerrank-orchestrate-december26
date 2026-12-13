"""Figures a request asks for, and the plain wording of the final explanation. All code."""

from __future__ import annotations

import math
import re

from agent.allocate import Allocation, Terms
from agent.caveats import (
    NOTE_ROOM_CHARS,
    REASON_ROOM_CHARS,
    fragile_sentence,
    rejected_sentence,
    runner_up_sentence,
    unfair_sentence,
    with_extras,
)
from agent.completed import completed_sentence
from agent.db import Dataset, Request
from agent.leftover import blocker
from agent.metrics import Candidate
from agent.peers import target_sentence

_TOLERANCE = re.compile(
    r"\b(largest number|tolerate|how many more|maximum number|would still (meet|pass)|"
    r"if one of|(one more|one additional|another|a second|second) [^.?]{0,40}"
    r"(fail\w*|returns?|errors?|substitutions?|cancel\w*|no.shows?|misrout\w*))",
    re.I,
)
_ONE_MORE = re.compile(
    r"\b(if one of|(one more|one additional|another|a second|second) [^.?]{0,40}"
    r"(fail\w*|returns?|errors?|substitutions?|cancel\w*|no.shows?|misrout\w*))",
    re.I,
)
_ROOM = re.compile(
    r"\b(still have room|would have room|have room|has room|room (remains|left)|how much room|"
    r"another dollar|additional (dollar|spend|money)|could still expand|new money)\b",
    re.I,
)
_MARGIN = re.compile(r"\b(percentage.point|cushion)\b", re.I)
_SHARE = re.compile(r"\b(share of|per 100)\b", re.I)
_SHARE_OF = re.compile(r"\bshare of\b", re.I)
_SHORTFALL = re.compile(r"\b(shortfall|could afford|can buy|buy the)\b", re.I)
_SNAKE = re.compile(r"\b[A-Za-z]+(?:_[A-Za-z]+)+\b")
_SCOPE = re.compile(r"\bscope_\d+\b")
MAX_FUNDED_SHOWN = 2


def words(name: str) -> str:
    return name.replace("_", " ")


def plain(text: str, regions: dict[str, str]) -> str:
    """Market names instead of scope IDs, ordinary words instead of field names."""
    text = _SCOPE.sub(lambda m: regions.get(m.group(0), m.group(0)), text)
    return _SNAKE.sub(lambda m: words(m.group(0)), text)


def _pct(value: float) -> str:
    return f"{round(value, 2):g}%"


def _allowed(request: Request, denominator: int) -> str:
    """The most failures, or the fewest successes, that still pass."""
    bound = request.secondary_limit_pct * denominator / 100
    if request.secondary_operator == "<=":
        return f"at most {math.floor(bound + 1e-9)}"
    return f"at least {math.ceil(bound - 1e-9)}"


def _shown(request: Request, options: list[Candidate], plan: list[Allocation]) -> list[Candidate]:
    """The funded ads, plus the biggest seller that the limit ruled out."""
    funded = {(a.ad_id, a.scope_id) for a in plan}
    counted = [o for o in options if o.numerator is not None and o.denominator]
    shown = [o for o in counted if (o.ad_id, o.scope_id) in funded][:MAX_FUNDED_SHOWN]
    failed = [o for o in counted if o.meets_limit(request) is False]
    if failed:
        shown.append(max(failed, key=lambda o: (o.outcomes or 0, o.ad_id)))
    return shown


def _tolerance(request: Request, option: Candidate, region: str, one_more: bool) -> str:
    count, total = option.numerator or 0, option.denominator or 0
    text = f"{option.ad_id} in {region}: {count} of {total}, {_allowed(request, total)} allowed"
    if one_more and total:
        at_most = request.secondary_operator == "<="
        rate = 100 * (count + (1 if at_most else -1)) / total
        limit = request.secondary_limit_pct
        passes = rate <= limit + 1e-9 if at_most else rate >= limit - 1e-9
        text += f"; one more failure gives {_pct(rate)} ({'passes' if passes else 'fails'})"
    return f"{text}."


def _room(
    data: Dataset,
    request: Request,
    terms: Terms,
    options: list[Candidate],
    plan: list[Allocation],
) -> str:
    """Cap room that some passing ad could really take; otherwise say there is none."""
    funded = {(a.ad_id, a.scope_id): a.amount_usd for a in plan}
    parts = []
    for scope in data.scopes(request.case_id):
        if not scope["eligible"]:
            continue
        spent = sum(v for (_, scope_id), v in funded.items() if scope_id == scope["scope_id"])
        open_ad = any(
            not blocker(data, request, terms, o, funded.get((o.ad_id, o.scope_id), 0.0))
            for o in options
            if o.scope_id == scope["scope_id"]
        )
        cap = scope["max_spend_usd"]
        if not open_ad or (cap is not None and cap - spent < 0.01):
            room = "$0 usable"
        else:
            room = "no market cap" if cap is None else f"${cap - spent:g}"
        parts.append(f"{scope['region']} {room}")
    return f"Room left: {', '.join(parts)}." if parts else ""


def _margin(request: Request, option: Candidate, region: str) -> str:
    rate = option.rate_pct or 0.0
    gap = abs(request.secondary_limit_pct - rate)
    side = "inside" if option.meets_limit(request) else "outside"
    return f"{option.ad_id} in {region} is {round(gap, 2):g} points {side} the limit."


def _delivered_share(data: Dataset, request: Request, option: Candidate, region: str) -> str:
    """Qualifying outcomes as a share of the widest funnel step for this ad."""
    totals: dict[str, int] = {}
    for delivery in option.delivery_ids:
        for event in {r["event"] for r in data.funnel(delivery, request.as_of)}:
            latest = data.outcome(delivery, event, request.as_of)
            if latest and latest["count"] is not None:
                totals[event] = totals.get(event, 0) + int(latest["count"])
    top = max(totals.values(), default=0)
    reached = totals.get(request.success_event)
    if not top or reached is None or reached >= top:
        return ""
    return f"{option.ad_id} in {region}: {reached} of {top} starts, {_pct(100 * reached / top)}."


def asked_figures(
    data: Dataset,
    request: Request,
    options: list[Candidate],
    plan: list[Allocation],
    terms: Terms | None = None,
) -> list[str]:
    """One sentence for each kind of figure the request asks for."""
    question = request.question
    regions = {s["scope_id"]: s["region"] for s in data.scopes(request.case_id)}
    shown = _shown(request, options, plan)
    funded = {(a.ad_id, a.scope_id) for a in plan}
    sentences = []
    if _TOLERANCE.search(question):
        one_more = bool(_ONE_MORE.search(question))
        sentences += [_tolerance(request, o, regions[o.scope_id], one_more) for o in shown]
    if _MARGIN.search(question):
        sentences += [_margin(request, o, regions[o.scope_id]) for o in shown]
    if _SHARE_OF.search(question):
        sentences += [
            _delivered_share(data, request, o, regions[o.scope_id])
            for o in options
            if (o.ad_id, o.scope_id) in funded
        ]
    if _ROOM.search(question):
        sentences.append(_room(data, request, terms or Terms(), options, plan))
    return [s for s in sentences if s]


def shortfall_sentence(
    request: Request, plan: list[Allocation], comparisons: list[dict[str, object]]
) -> str:
    """Whether the quoted test fits in what is left, when the request asks."""
    costs = [c.get("estimated_cost_usd") for c in comparisons if c.get("status") == "proposed"]
    cost = next((c for c in costs if isinstance(c, int | float)), None)
    if cost is None or not _SHORTFALL.search(request.question):
        return ""
    left = request.budget_usd - sum(a.amount_usd for a in plan)
    gap = cost - left
    verdict = f"short by ${gap:g}" if gap > 0 else f"${-gap:g} to spare"
    return f"The test costs ${cost:g} against ${left:g} left: {verdict}."


def limit_sentence(request: Request, options: list[Candidate], plan: list[Allocation]) -> str:
    bound = "maximum" if request.secondary_operator == "<=" else "minimum"
    rule = f"the {_pct(request.secondary_limit_pct)} {bound} {words(request.secondary_metric)}"
    by_key = {(o.ad_id, o.scope_id): o for o in options}
    rates = [
        f"{a.ad_id} {_pct(by_key[(a.ad_id, a.scope_id)].rate_pct or 0.0)}"
        for a in plan[:MAX_FUNDED_SHOWN]
    ]
    if not rates:
        return f"Nothing is funded against {rule} limit."
    return f"Limit check against {rule}: {', '.join(rates)}."


def finish(
    text: str,
    data: Dataset,
    request: Request,
    options: list[Candidate],
    plan: list[Allocation],
    terms: Terms | None = None,
    comparisons: list[dict[str, object]] | None = None,
) -> str:
    """Plain words, the limit if the writer left it out, then the asked figures."""
    regions = {s["scope_id"]: s["region"] for s in data.scopes(request.case_id)}
    parts = [text.strip()]
    if "limit" not in text.lower() and f"{request.secondary_limit_pct:g}%" not in text:
        parts.append(limit_sentence(request, options, plan))
    parts += asked_figures(data, request, options, plan, terms)
    parts.append(shortfall_sentence(request, plan, comparisons or []))
    parts.append(unfair_sentence(comparisons or []))
    parts.append(target_sentence(data, request))
    body = " ".join(p for p in parts if p)
    reason = rejected_sentence(request, options, plan, terms or Terms())
    body = with_extras(body, [reason], REASON_ROOM_CHARS)
    notes = [runner_up_sentence(request, options, plan, terms or Terms(), text)]
    if not _ONE_MORE.search(request.question):
        notes.insert(0, fragile_sentence(request, options, plan))
    tested = completed_sentence(data, request, plan, comparisons or [])
    body = with_extras(body, notes, NOTE_ROOM_CHARS)
    return plain(f"{body} {tested}".strip(), regions)


def computed_shares(data: Dataset, request: Request, options: list[Candidate]) -> list[str]:
    """Funnel shares and clicks per 100 playbacks, only when the request asks for one."""
    if not _SHARE.search(request.question):
        return []
    lines = []
    for option in options:
        totals: dict[str, int] = {}
        for delivery in option.delivery_ids:
            for event in {r["event"] for r in data.funnel(delivery, request.as_of)}:
                latest = data.outcome(delivery, event, request.as_of)
                if latest and latest["count"] is not None:
                    totals[event] = totals.get(event, 0) + int(latest["count"])
            for row in data.segments(delivery, request.as_of):
                if row["playbacks_at_start"]:
                    rate = 100 * row["cta_clicks"] / row["playbacks_at_start"]
                    lines.append(
                        f"Computed: {option.ad_id} from {row['segment_start_ms'] / 1000:g}s: "
                        f"{rate:.2f} button clicks per 100 playbacks."
                    )
        top = max(totals.values(), default=0)
        for event, count in sorted(totals.items(), key=lambda i: -i[1]):
            if top and count < top:
                lines.append(
                    f"Computed: {option.ad_id} in {option.scope_id}: {count} {words(event)} of "
                    f"{top} at the widest step, {100 * count / top:.2f}%."
                )
    return lines
