"""When two arms differ in more than one way, no single element gets the credit. All code."""

from __future__ import annotations

import re
from typing import Any

from agent.db import Dataset, Row

_PARTS = (("ad_copy", "ad copy"), ("cta", "button"), ("media_path", "image or video"))
_VAGUE = re.compile(r"planned comparison|changed the presentation", re.I)
MIXED = "More than one thing changed"


def changed_parts(data: Dataset, test: dict[str, Any]) -> list[str]:
    """What the two delivered ads actually differ in, read from the ad catalog."""
    ads = [data.ads[arm["ad_id"]] for arm in test["arms"]]
    if len(ads) != 2:
        return []
    return [name for column, name in _PARTS if ads[0][column] != ads[1][column]]


def _listed(parts: list[str]) -> str:
    return " and ".join([", ".join(parts[:-1]), parts[-1]]) if len(parts) > 1 else parts[0]


def describe_comparison(data: Dataset, test: dict[str, Any], record: dict[str, Any]) -> None:
    """Name the real differences and say the result belongs to the whole ad."""
    parts = changed_parts(data, test)
    if parts and _VAGUE.search(" ".join(record["varied"])):
        record["varied"] = parts
    if len(parts) < 2 or test.get("not_fair"):
        return
    finding = str(record["finding"])
    if MIXED in finding:
        return
    record["finding"] = (
        f"{finding} {MIXED} ({_listed(parts)}), so the result belongs to the whole ad."
    )


def hedge_creative(data: Dataset, creative: list[Row], tests: list[dict[str, Any]]) -> list[Row]:
    """Mark advice that rests on an ad whose test changed several things together."""
    mixed: dict[str, list[str]] = {}
    for test in tests:
        parts = changed_parts(data, test)
        if len(parts) < 2:
            continue
        for key in [test["comparison_id"], *(arm["ad_id"] for arm in test["arms"])]:
            mixed[key] = parts
    result = []
    for item in creative:
        found = next(
            (mixed[k] for k in (item.get("source_id"), item.get("ad_variant_id")) if k in mixed),
            None,
        )
        if found:
            note = (
                f"The test changed the {_listed(found)} together, "
                "so this element is not proven on its own."
            )
            change = str(item.get("proposed_change", "")).rstrip(" .")
            item = {**item, "proposed_change": f"{change}. {note}"}
        result.append(item)
    return result
