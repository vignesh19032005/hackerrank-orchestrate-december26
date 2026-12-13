"""Credit, peer references and quoted wording: claims must rest on what is really there."""

from types import SimpleNamespace
from typing import Any

from agent.attribution import describe_comparison, hedge_creative
from agent.creative import frame_times
from agent.db import Dataset
from agent.peers import peer_evidence, target_sentence
from agent.quotes import check_quotes
from evaluation.claims import misbound


def _ad(ad_id: str, copy: str, cta: str = "Shop", source: str = "campaign") -> dict[str, Any]:
    return {
        "ad_id": ad_id,
        "ad_copy": copy,
        "cta": cta,
        "media_path": "m.jpg",
        "ad_source": source,
        "campaign_id": "campaign_1",
        "brand": "Peer Co",
    }


ADS = {
    "ad_1": _ad("ad_1", "Order ahead. Save time."),
    "ad_2": _ad("ad_2", "Visit today. Save time.", "Learn more"),
    "ad_3": _ad("ad_3", "Peer copy", source="peer"),
}
TEST = {"comparison_id": "ab-test_1", "arms": [{"ad_id": "ad_1"}, {"ad_id": "ad_2"}]}


def test_two_changes_give_no_single_element_credit() -> None:
    data: Any = SimpleNamespace(ads=ADS)
    record = {"varied": ["The planned comparison changed the presentation."], "finding": "A won."}
    describe_comparison(data, TEST, record)
    assert record["varied"] == ["ad copy", "button"]
    assert "belongs to the whole ad" in record["finding"]
    advice = [{"ad_variant_id": "ad_1", "proposed_change": "Keep the opening line."}]
    assert "not proven on its own" in hedge_creative(data, advice, [TEST])[0]["proposed_change"]


def test_named_peer_delivery_gives_a_target_marked_as_benchmark() -> None:
    row = {
        "delivery_id": "delivery_9",
        "ad_id": "ad_3",
        "delivery_date": "2026-01-01",
        "impressions": 1000,
        "clicks": 20,
        "interactions": 30,
    }
    data: Any = SimpleNamespace(ads=ADS, delivery=lambda delivery_id, as_of: row)
    request: Any = SimpleNamespace(
        question="Set an engagement target from delivery_9.",
        as_of="2026-02-01",
        campaign_id="campaign_1",
    )
    assert "3.00% interactions per impression" in target_sentence(data, request)
    assert "benchmark only" in peer_evidence(data, request)["delivery_9"]


def test_a_quote_the_image_does_not_contain_is_removed() -> None:
    data: Any = SimpleNamespace(ads=ADS)
    viewer: Any = SimpleNamespace(transcribe=lambda ad: "THIS PLAYER WON\n$50,000")
    advice = [
        {
            "ad_variant_id": "ad_1",
            "proposed_change": "Replace 'WON IN A 50-1 UPSET' with plain words.",
            "reference": "Headline reads: 'WON IN A 50-1 UPSET'",
        },
        {"ad_variant_id": "ad_1", "reference": "Headline reads: 'THIS PLAYER WON $50,000'"},
    ]
    advice.append({"ad_variant_id": "ad_1", "proposed_change": "Headline: 'A brand new line'."})
    removed, kept, proposal = check_quotes(data, viewer, advice, {"steps": []})
    assert proposal == advice[2]
    assert "UPSET" not in removed["proposed_change"] + removed["reference"]
    assert kept == advice[1]


def test_a_figure_moved_to_another_ad_is_caught() -> None:
    book = {("ad_1", "Boston"): {4.0, 6.5}, ("ad_2", "Seattle"): {9.0, 12.0}}
    assert misbound("ad_1 costs $4 per order, compared with $9 for ad_2.", book, set()) == []
    assert misbound("It costs less than ad_2, at $4 per order.", book, set()) == []
    assert misbound("ad_1 costs $9 per order.", book, set()) == [("ad_1", 9.0)]


def test_placement_is_judged_on_the_seconds_that_ran() -> None:
    times = frame_times(40.0, (31.7, 35.8))
    assert times[0] == 31.7 and times[-1] <= 35.8
    data: Any = SimpleNamespace(
        deliveries=lambda scope, as_of: [{"ad_id": "ad_1", "delivery_id": "delivery_1"}],
        segments=lambda delivery, as_of: [
            {"segment_start_ms": 1700, "segment_end_ms": 2883},
            {"segment_start_ms": 2883, "segment_end_ms": 5400},
        ],
    )
    assert Dataset.played(data, "ad_1", {"scope_1"}, "2026-01-01") == (1.7, 5.4)
    assert Dataset.played(data, "ad_2", {"scope_1"}, "2026-01-01") is None
