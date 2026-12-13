"""Claim ledger: figures keyed by ad and market, built from the row, to check its sentences.

Deliberately cautious: a clause is judged only when it names exactly one ad, and a figure is
reported only when it belongs to some other ad or market in the same row.
"""

from __future__ import annotations

import re
from typing import Any

from agent.db import Dataset, Request
from agent.metrics import candidates

Ledger = dict[tuple[str, str], set[float]]

_AD = re.compile(r"\bad_\d+\b", re.I)
# A comparison puts two ads in one sentence, so each side of it is judged separately.
_CLAUSE_END = re.compile(
    r"(?<=[.!?;])\s+|,?\s+\b(?:compared (?:to|with)|while|whereas|versus|but|and|"
    r"outperforming|exceeds?)\b\s+"
)
# "cheaper than ad_1, at $3" describes the subject, not ad_1.
_THAN_AD = re.compile(r"\bthan ad_\d+\b(?!')", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_FIGURE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)|(\d+(?:\.\d+)?)\s?%")
_ARM = re.compile(r"\((ad_\d+)\): ([^()]*\([^()]*\)[^()]*?%)")


def _figures(values: list[Any]) -> set[float]:
    return {round(float(v), 2) for v in values if isinstance(v, int | float)}


def _amounts(text: str) -> list[float]:
    return [float((money or pct).replace(",", "")) for money, pct in _FIGURE.findall(text)]


def ledger(
    data: Dataset,
    request: Request,
    allocations: list[Any],
    metrics: list[Any],
    comparisons: list[Any],
) -> Ledger:
    regions = {s["scope_id"]: s["region"] for s in data.scopes(request.case_id)}
    book: Ledger = {}

    def add(ad_id: str, region: str, values: list[Any]) -> None:
        book.setdefault((ad_id, region), set()).update(_figures(values))

    for item in metrics:
        add(
            item["ad_variant_id"],
            regions.get(item["scope"]["scope_id"], ""),
            [item.get("spend_usd"), item["primary"]["value"], item["secondary"]["value"]],
        )
    for line in allocations:
        region = regions.get(line["scope"]["scope_id"], "")
        add(line["ad_variant_id"], region, [line["allocation_usd"]])
    for record in comparisons:
        for ad_id, text in _ARM.findall(str(record.get("finding", ""))):
            add(ad_id, "", list(_amounts(text)))
    return book


def misbound(text: str, book: Ledger, shared: set[float]) -> list[tuple[str, float]]:
    """(ad, figure) pairs where a clause gives an ad a figure that is another's."""
    regions = {region for _, region in book if region}
    everything = set().union(set(), *book.values())
    found = []
    # "A and B ... 93% and 92% respectively" cannot be split into clauses.
    sentences = [x for x in _SENTENCE_END.split(text) if "respectively" not in x]
    for clause in _CLAUSE_END.split(_THAN_AD.sub("than the other", " ".join(sentences))):
        ads = {a.lower() for a in _AD.findall(clause)}
        if len(ads) != 1:
            continue
        ad = ads.pop()
        named = {r for r in regions if re.search(rf"\b{re.escape(r)}\b", clause)}
        own = {key: values for key, values in book.items() if key[0] == ad}
        here = {key: values for key, values in own.items() if key[1] in named}
        mine = set().union(shared, *(here or own).values())
        found += [(ad, f) for f in _amounts(clause) if not _near(f, mine) and _near(f, everything)]
    return found


def _near(figure: float, known: set[float]) -> bool:
    return any(abs(figure - k) < 0.011 or figure in (round(k, 1), round(k)) for k in known)


def _shared(data: Dataset, request: Request, allocations: list[Any]) -> set[float]:
    """Figures that describe the request or a market cap, not any one ad."""
    spent = sum(float(line["allocation_usd"]) for line in allocations)
    values: list[Any] = [
        request.budget_usd,
        request.secondary_limit_pct,
        request.outcome_value_usd,
        request.incentive_cost_usd,
        spent,
        request.budget_usd - spent,
        *(s["max_spend_usd"] for s in data.scopes(request.case_id)),
        *_amounts(request.question),
    ]
    return _figures(values)


def metric_problems(data: Dataset, request: Request, metrics: list[Any]) -> list[str]:
    """Reported spend and limit results must equal a fresh recount of the records."""
    options = {(c.ad_id, c.scope_id): c for c in candidates(data, request)}
    problems = []
    for item in metrics:
        key = (item["ad_variant_id"], item["scope"]["scope_id"])
        option = options.get(key)
        if option is None:
            problems.append(f"metrics name {key[0]} in {key[1]}, which has no history there")
            continue
        second = item["secondary"]
        if (
            abs(float(item.get("spend_usd", -1)) - option.spend_usd) > 0.005
            or second["value"] != option.rate_pct
            or second["meets_limit"] != option.meets_limit(request)
        ):
            problems.append(f"metrics for {key[0]} in {key[1]} do not match the records")
    return problems


def claim_problems(
    data: Dataset, request: Request, parsed: dict[str, list[Any]], rationale: str
) -> list[str]:
    allocations = parsed["allocations_json"]
    metrics = parsed["decision_metrics_json"]
    book = ledger(data, request, allocations, metrics, parsed["comparisons_json"])
    wrong = misbound(rationale, book, _shared(data, request, allocations))
    return metric_problems(data, request, metrics) + [
        f"the rationale gives {ad_id} a figure of {figure:g} that belongs elsewhere"
        for ad_id, figure in wrong
    ]
