"""Tools the model may call. Each is read-only and limited to the current case and date."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from agent.creative import CreativeViewer
from agent.db import Dataset, Request, Row
from agent.experiments import completed_tests, result_text
from agent.metrics import Candidate

MAX_RESULT_CHARS = 5000
MAX_PEERS = 6


def _spec(name: str, description: str, **properties: str) -> dict[str, Any]:
    fields = {k: {"type": "string", "description": v} for k, v in properties.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": fields, "required": list(properties)},
        },
    }


TOOL_SPECS = [
    _spec(
        "inspect_creative",
        "See the copy, button and actual image or video frames of one ad. Use before claiming "
        "anything about what an ad shows. Do not use it to judge performance.",
        ad_id="Ad ID such as ad_12",
    ),
    _spec(
        "get_ab_tests",
        "Completed two-arm comparisons for this case with per-arm results. Use when the request "
        "asks what a test showed or what changed. Returns nothing when no test was run.",
    ),
    _spec(
        "get_video_segments",
        "Playback and button clicks by timestamp for one video ad. Use to choose an opening to "
        "test. Segment clicks are not purchases and cannot justify funding.",
        ad_id="Ad ID of a video ad",
    ),
    _spec(
        "get_peer_creatives",
        "Creatives from similar companies for this campaign. Use for test ideas only, never as "
        "proof of what this client will achieve.",
    ),
    _spec(
        "get_delivery",
        "One delivery record with audience, spend and how its results were counted. Use when the "
        "request names a delivery ID or a past report.",
        delivery_id="Delivery ID such as delivery_12",
    ),
    _spec(
        "get_account_notes",
        "All spending limit notes and counting definitions visible on the decision date, "
        "including drafts that were replaced. Use to explain why an option has no room.",
    ),
]


class Toolbox:
    """Executes tool calls and remembers which sources were actually read."""

    def __init__(
        self,
        data: Dataset,
        viewer: CreativeViewer,
        request: Request,
        options: list[Candidate],
    ) -> None:
        self.data, self.viewer, self.request, self.options = data, viewer, request, options
        self.sources: dict[str, str] = {}
        self._handlers: dict[str, Callable[..., str]] = {
            "inspect_creative": self.inspect_creative,
            "get_ab_tests": self.get_ab_tests,
            "get_video_segments": self.get_video_segments,
            "get_peer_creatives": self.get_peer_creatives,
            "get_delivery": self.get_delivery,
            "get_account_notes": self.get_account_notes,
        }

    def run(self, name: str, arguments: dict[str, Any]) -> str:
        """Call one tool. Bad names or arguments return an error the model can read."""
        handler = self._handlers.get(name)
        if handler is None:
            return f"error: unknown tool {name}"
        try:
            return handler(**arguments)[:MAX_RESULT_CHARS]
        except (TypeError, KeyError, ValueError) as error:
            return f"error: {error}"

    def _case_ad(self, ad_id: str) -> Row:
        ad = self.data.ads.get(ad_id)
        if ad is None or ad["campaign_id"] != self.request.campaign_id:
            raise ValueError(f"{ad_id} is not an ad of {self.request.campaign_id}")
        return ad

    def inspect_creative(self, ad_id: str) -> str:
        ad = self._case_ad(ad_id)
        seen = self.viewer.describe(ad)
        self.sources[ad_id] = f"Copy: {ad['ad_copy'][:120]}. Media inspected: {seen[:160]}"
        return f"copy: {ad['ad_copy']}\nbutton: {ad['cta']}\nmedia: {seen}"

    def get_ab_tests(self) -> str:
        tests = completed_tests(self.data, self.request)
        if not tests:
            return "No completed comparison is visible for this case."
        for test in tests:
            self.sources[test["comparison_id"]] = result_text(self.request, test)[:300]
        return json.dumps(tests, ensure_ascii=False)

    def get_video_segments(self, ad_id: str) -> str:
        self._case_ad(ad_id)
        rows = [
            segment
            for option in self.options
            if option.ad_id == ad_id
            for delivery in option.delivery_ids
            for segment in self.data.segments(delivery, self.request.as_of)
        ]
        for row in rows:
            start, end = row["segment_start_ms"] / 1000, row["segment_end_ms"] / 1000
            self.sources[row["segment_report_id"]] = (
                f"{ad_id} {start:g}-{end:g}s: {row['playbacks_at_start']} to "
                f"{row['playbacks_at_end']} playbacks, {row['cta_clicks']} button clicks"
            )
        return json.dumps(rows) if rows else "No segment metrics for this ad."

    def get_peer_creatives(self) -> str:
        peers = [
            ad
            for ad in self.data.ads.values()
            if ad["campaign_id"] == self.request.campaign_id and ad["ad_source"] == "peer"
        ][:MAX_PEERS]
        for ad in peers:
            self.sources[ad["ad_id"]] = f"Peer creative from {ad['brand']}: {ad['ad_copy'][:140]}"
        fields = ("ad_id", "brand", "ad_copy", "cta")
        return json.dumps([{k: ad[k] for k in fields} for ad in peers], ensure_ascii=False)

    def get_delivery(self, delivery_id: str) -> str:
        for scope in self.data.scopes(self.request.case_id):
            for row in self.data.deliveries(scope["scope_id"], self.request.as_of):
                if row["delivery_id"] != delivery_id:
                    continue
                self.sources[delivery_id] = (
                    f"{row['ad_id']} in {scope['scope_id']} on {row['delivery_date']}, "
                    f"${row['spend_usd']:g} spent, eligible={scope['eligible']}"
                )
                reports = self.data.funnel(delivery_id, self.request.as_of)
                record = {"delivery": row, "scope": scope, "reports": reports}
                return json.dumps(record, ensure_ascii=False)
        return f"{delivery_id} is not part of this case."

    def get_account_notes(self) -> str:
        keys = ("limit_id", "scope_id", "ad_id", "max_spend_usd", "effective_on", "reason")
        notes = [
            {k: limit[k] for k in keys}
            for scope in self.data.scopes(self.request.case_id)
            for limit in self.data.limits(scope["scope_id"], self.request.as_of)
        ]
        definitions = sorted(
            {
                report["measurement_definition"]
                for option in self.options
                for delivery in option.delivery_ids
                for report in self.data.funnel(delivery, self.request.as_of)
                if report["measurement_definition"]
            }
        )
        record = {"limit_notes": notes, "counting_definitions": definitions}
        return json.dumps(record, ensure_ascii=False)
