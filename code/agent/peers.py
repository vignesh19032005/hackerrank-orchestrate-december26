"""Peer deliveries the request names as a reference. Descriptive figures only, never proof."""

from __future__ import annotations

import re

from agent.db import Dataset, Request, Row

_NAMED = re.compile(r"\bdelivery_\d+\b")
_ASKS_TARGET = re.compile(r"\bengagement\b", re.I)


def peer_references(data: Dataset, request: Request) -> list[Row]:
    """Named deliveries of this campaign's peer ads that had run by the decision date."""
    found = []
    for delivery_id in sorted(set(_NAMED.findall(request.question))):
        row = data.delivery(delivery_id, request.as_of)
        if row is None:
            continue
        ad = data.ads[row["ad_id"]]
        if ad["ad_source"] == "peer" and ad["campaign_id"] == request.campaign_id:
            found.append(row)
    return found


def _rates(row: Row) -> str:
    shown = row["impressions"]
    return (
        f"{100 * row['interactions'] / shown:.2f}% interaction rate "
        f"({row['interactions']:,} of {shown:,} impressions), "
        f"{100 * row['clicks'] / shown:.2f}% click-through"
    )


def peer_evidence(data: Dataset, request: Request) -> dict[str, str]:
    return {
        row["delivery_id"]: f"Peer reference from {data.ads[row['ad_id']]['brand']} on "
        f"{row['delivery_date']}: {_rates(row)}. A benchmark only, not proof for this client."
        for row in peer_references(data, request)
        if row["impressions"]
    }


def target_sentence(data: Dataset, request: Request) -> str:
    """Answer a request for an engagement target from the peer delivery it names."""
    if not _ASKS_TARGET.search(request.question):
        return ""
    usable = [r for r in peer_references(data, request) if r["impressions"]]
    if not usable:
        return ""
    row = usable[0]
    rate = 100 * row["interactions"] / row["impressions"]
    brand = data.ads[row["ad_id"]]["brand"]
    return (
        f"Engagement target from the {brand} reference {row['delivery_id']}: {rate:.2f}% "
        "interactions per impression, a peer benchmark rather than a forecast."
    )
