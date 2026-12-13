"""Quoted wording in creative advice must really appear in the ad. Checked before it is kept."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from agent.creative import CreativeViewer
from agent.db import Dataset, Row

# Every quote is paired first, so a short one cannot shift the pairing of the next.
_QUOTED = re.compile(r"(?<!\w)['‘]([^'‘’]+?)['’](?!\w)|[“\"]([^“”\"]+)[”\"]")
MIN_QUOTE_CHARS = 12
# Share of a quote that must be found, so that a line break or symbol does not reject it.
MIN_FOUND = 0.9
_FIELDS = ("element", "proposed_change", "reference")
REPLACEMENT = "the current wording"


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _quotes(item: Row) -> list[str]:
    """Only the reference says what is already there; a quoted new headline is a proposal."""
    found = [a or b for a, b in _QUOTED.findall(str(item.get("reference", "")))]
    return [quote for quote in found if len(quote) >= MIN_QUOTE_CHARS]


def _found(quote: str, seen: str) -> bool:
    wanted = _squash(quote)
    if not wanted:
        return True
    # A wrong digit changes the claim, so model names and figures must match exactly.
    if any(_squash(word) not in seen for word in re.findall(r"\S*\d\S*", quote)):
        return False
    blocks = SequenceMatcher(None, wanted, seen, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size >= 4) >= MIN_FOUND * len(wanted)


def check_quotes(
    data: Dataset, viewer: CreativeViewer, creative: list[Row], trace: dict[str, Any]
) -> list[Row]:
    """Keep a quote found in ad copy or a second enlarged read of the media; else remove it."""
    written = _squash(" ".join(f"{a['ad_copy']} {a['cta']}" for a in data.ads.values()))
    result = []
    for item in creative:
        ids = [item.get("ad_variant_id"), item.get("source_id")]
        ads = [data.ads[i] for i in dict.fromkeys(ids) if i in data.ads]
        unknown = [q for q in _quotes(item) if _squash(q) not in written]
        if unknown and ads:
            seen = _squash(" ".join(viewer.transcribe(ad) for ad in ads))
            wrong = [q for q in unknown if seen and not _found(q, seen)]
            if wrong:
                trace["steps"].append({"tool": "removed_unconfirmed_quote", "quotes": wrong})
                item = _without(item, wrong, ads[0])
                if _rests_on_misread(item, wrong, seen):
                    continue
        result.append(item)
    return result


def _rests_on_misread(item: Row, wrong: list[str], seen: str) -> bool:
    """True when the advice still turns on a model number or figure that is not in the ad."""
    misread = {
        _squash(word)
        for quote in wrong
        for word in re.findall(r"\S*\d\S*", quote)
        if _squash(word) not in seen
    }
    change = _squash(str(item.get("proposed_change", "")))
    return any(word and word in change for word in misread)


def _without(item: Row, wrong: list[str], ad: Row) -> Row:
    """Take the unconfirmed words out and point the reference at the real ad copy."""
    cleaned = dict(item)
    for field in _FIELDS:
        text = str(cleaned.get(field, ""))
        for quote in wrong:
            # Take a leading "the" and a trailing noun with it, so the sentence still reads.
            pattern = (
                rf"(?:\bthe )?['‘\"“]{re.escape(quote)}['’\"”](?: (?:text|message|headline|line))?"
            )
            text = re.sub(pattern, REPLACEMENT, text, flags=re.I)
        cleaned[field] = text
    if REPLACEMENT in str(cleaned.get("reference", "")):
        first = re.split(r"(?<=[.!?])\s+", str(ad["ad_copy"]).strip())[0]
        cleaned["reference"] = f"Ad copy of {ad['ad_id']}: “{first}”"
    return cleaned
