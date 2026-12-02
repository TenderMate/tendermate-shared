from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator

import betterproto
import pytest
from grpclib.const import Status
from grpclib.exceptions import GRPCError
from grpclib.testing import ChannelFor
from tendermate_shared.grpc.tendermate.agent.v1 import (
    AnalysisRecord,
    MatchResult,
    OnboardResult,
    OnboardSiteEvent,
    OnboardSiteRequest,
    OnboardStep,
    Product,
    SearchRequest,
    SearchServiceBase,
    SearchServiceStub,
    Site,
    UnitConversion,
)


def _numbers(message: type[betterproto.Message]) -> dict[str, int]:
    return {
        f.name: f.metadata["betterproto"].number
        for f in dataclasses.fields(message)  # type: ignore[arg-type]
    }


def test_sale_terms_round_trip() -> None:
    sent = MatchResult(
        product_id="p1",
        price_unit="м",
        order_multiple=100.0,
        unit_conversions=[UnitConversion(name="км", multiplier=1000.0, source="site")],
        ai_analyses=[
            AnalysisRecord(
                candidate_url="u",
                price_unit="упак",
                order_multiple=1.0,
                unit_conversions=[UnitConversion(name="шт", multiplier=0.01, source="name")],
            )
        ],
    )
    got = MatchResult().parse(bytes(sent))
    assert (got.price_unit, got.order_multiple) == ("м", 100.0)
    assert got.unit_conversions[0] == UnitConversion(name="км", multiplier=1000.0, source="site")
    record = got.ai_analyses[0]
    assert (record.price_unit, record.order_multiple) == ("упак", 1.0)
    assert record.unit_conversions[0].multiplier == 0.01  # double: exact, unlike the float prices


def test_message_without_terms_reads_as_unknown() -> None:
    got = MatchResult().parse(bytes(MatchResult(product_id="p1", price=1.5)))
    assert (got.price_unit, got.order_multiple, got.unit_conversions) == ("", 0.0, [])


def test_match_result_field_numbers() -> None:
    # The backend and the agent are released separately: a number must never change.
    assert _numbers(MatchResult) == {
        "product_id": 1,
        "matched": 2,
        "url": 3,
        "name": 4,
        "price": 5,
        "sku": 6,
        "confidence": 7,
        "ai_reasoning": 8,
        "ai_analyses": 9,
        "category": 10,
        "error": 11,
        "price_unit": 12,
        "order_multiple": 13,
        "unit_conversions": 14,
        "site_id": 15,
        "site_error": 16,
    }


def test_new_site_fields_numbers() -> None:
    assert _numbers(Site) == {"site_id": 1, "domain": 2, "name": 3, "adapter_json": 4}
    assert _numbers(SearchRequest)["sites"] == 3
    assert _numbers(Product)["site_ids"] == 6
    assert _numbers(OnboardSiteRequest) == {
        "onboarding_id": 1,
        "domain": 2,
        "start_url": 3,
        "probe_queries": 4,
        "previous_adapter_json": 5,
    }
    assert _numbers(OnboardStep) == {"step": 1, "message": 2}
    assert _numbers(OnboardResult) == {"status": 1, "adapter_json": 2, "kind": 3, "report": 4}
    assert _numbers(OnboardSiteEvent) == {"step": 1, "result": 2}


def test_request_with_sites_round_trip() -> None:
    sent = SearchRequest(
        job_id="j1",
        products=[Product(id="p1", name="Кабель", site_ids=["s2"])],
        sites=[Site(site_id="s2", domain="example.com", name="Пример", adapter_json="{}")],
    )
    got = SearchRequest().parse(bytes(sent))
    assert got.products[0].site_ids == ["s2"]
    assert got.sites[0] == Site(
        site_id="s2", domain="example.com", name="Пример", adapter_json="{}"
    )


def test_site_error_round_trip() -> None:
    sent = MatchResult(product_id="p1", error=True, site_id="s2", site_error="blocked")
    got = MatchResult().parse(bytes(sent))
    assert (got.error, got.site_id, got.site_error) == (True, "s2", "blocked")


def test_onboard_event_is_a_oneof() -> None:
    step = OnboardSiteEvent().parse(bytes(OnboardSiteEvent(step=OnboardStep("probe", "Открываю"))))
    assert betterproto.which_one_of(step, "event") == ("step", OnboardStep("probe", "Открываю"))
    done = OnboardResult(status="ok", adapter_json="{}", kind="url_template", report="Готово")
    result = OnboardSiteEvent().parse(bytes(OnboardSiteEvent(result=done)))
    assert betterproto.which_one_of(result, "event") == ("result", done)


class _Agent(SearchServiceBase):
    async def onboard_site(
        self, onboard_site_request: OnboardSiteRequest
    ) -> AsyncIterator[OnboardSiteEvent]:
        yield OnboardSiteEvent(step=OnboardStep(step="probe", message=onboard_site_request.domain))
        yield OnboardSiteEvent(result=OnboardResult(status="blocked", report="WAF"))


async def test_onboard_site_streams_over_grpc() -> None:
    async with ChannelFor([_Agent()]) as channel:
        events = [
            event
            async for event in SearchServiceStub(channel).onboard_site(
                OnboardSiteRequest(domain="example.com", start_url="https://example.com/")
            )
        ]
    assert [betterproto.which_one_of(e, "event")[0] for e in events] == ["step", "result"]
    assert events[0].step.message == "example.com"
    assert events[1].result.status == "blocked"


async def test_onboard_site_is_unimplemented_by_default() -> None:
    async with ChannelFor([SearchServiceBase()]) as channel:
        with pytest.raises(GRPCError) as err:
            async for _ in SearchServiceStub(channel).onboard_site(OnboardSiteRequest()):
                pass
    assert err.value.status is Status.UNIMPLEMENTED
