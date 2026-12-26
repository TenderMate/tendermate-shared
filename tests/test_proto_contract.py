from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import betterproto
import pytest
from tendermate_shared.grpc.tendermate.agent.v1 import AnalysisRecord, MatchResult, UnitConversion


def _numbers(message: type[betterproto.Message]) -> dict[str, int]:
    return {
        f.name: f.metadata["betterproto"].number
        for f in dataclasses.fields(message)  # type: ignore[arg-type]
    }


def test_sale_terms_round_trip() -> None:
    sent = MatchResult(
        product_id="p1",
        etm_price_unit="м",
        etm_order_multiple=100.0,
        etm_unit_conversions=[UnitConversion(name="км", multiplier=1000.0, source="etm")],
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
    assert (got.etm_price_unit, got.etm_order_multiple) == ("м", 100.0)
    assert got.etm_unit_conversions[0] == UnitConversion(name="км", multiplier=1000.0, source="etm")
    record = got.ai_analyses[0]
    assert (record.price_unit, record.order_multiple) == ("упак", 1.0)
    assert record.unit_conversions[0].multiplier == 0.01  # double: exact, unlike the float prices


def test_message_without_terms_reads_as_unknown() -> None:
    got = MatchResult().parse(bytes(MatchResult(product_id="p1", etm_price=1.5)))
    assert (got.etm_price_unit, got.etm_order_multiple, got.etm_unit_conversions) == ("", 0.0, [])


# ─── Candidate specs and tender key parameters (tender-apply T1) ─────────────


def test_candidate_specs_field_numbers() -> None:
    # The backend and the agent are released separately: a number must never change.
    # MatchResult 15/16 belong to the multi-site contract (16 site_error is already in use).
    assert _numbers(AnalysisRecord)["specs"] == 13
    assert _numbers(MatchResult)["key_parameters"] == 17


def test_candidate_specs_round_trip() -> None:
    sent = MatchResult(
        product_id="p1",
        key_parameters={"Номинальный ток": "16 А", "Число полюсов": "3"},
        ai_analyses=[
            AnalysisRecord(candidate_url="u", specs={"Номинальный ток": "16 А", "Страна": "Китай"})
        ],
    )
    got = MatchResult().parse(bytes(sent))
    assert list(got.key_parameters.items()) == [("Номинальный ток", "16 А"), ("Число полюсов", "3")]
    assert got.ai_analyses[0].specs == {"Номинальный ток": "16 А", "Страна": "Китай"}


# The v0.5.x shapes of the stream messages, as a consumer built before T1 sees them. Module level:
# betterproto resolves the type hints of nested messages through the module namespace.


@dataclass(eq=False, repr=False)
class _V05UnitConversion(betterproto.Message):
    name: str = betterproto.string_field(1)
    multiplier: float = betterproto.double_field(2)
    source: str = betterproto.string_field(3)


@dataclass(eq=False, repr=False)
class _V05AnalysisRecord(betterproto.Message):
    candidate_url: str = betterproto.string_field(1)
    candidate_name: str = betterproto.string_field(2)
    matched: bool = betterproto.bool_field(3)
    confidence: float = betterproto.float_field(4)
    reason: str = betterproto.string_field(5)
    identifier_match: bool = betterproto.bool_field(6)
    validation_score: float | None = betterproto.float_field(7, optional=True)
    price: float = betterproto.float_field(8)
    sku: str = betterproto.string_field(9)
    price_unit: str = betterproto.string_field(10)
    order_multiple: float = betterproto.double_field(11)
    unit_conversions: list[_V05UnitConversion] = betterproto.message_field(12)  # noqa: RUF009


@dataclass(eq=False, repr=False)
class _V05MatchResult(betterproto.Message):
    product_id: str = betterproto.string_field(1)
    matched: bool = betterproto.bool_field(2)
    etm_url: str = betterproto.string_field(3)
    etm_name: str = betterproto.string_field(4)
    etm_price: float = betterproto.float_field(5)
    etm_sku: str = betterproto.string_field(6)
    confidence: float = betterproto.float_field(7)
    ai_reasoning: str = betterproto.string_field(8)
    ai_analyses: list[_V05AnalysisRecord] = betterproto.message_field(9)  # noqa: RUF009
    category: str = betterproto.string_field(10)
    error: bool = betterproto.bool_field(11)
    etm_price_unit: str = betterproto.string_field(12)
    etm_order_multiple: float = betterproto.double_field(13)
    etm_unit_conversions: list[_V05UnitConversion] = betterproto.message_field(14)  # noqa: RUF009


def test_v05_consumer_reads_a_new_message() -> None:
    """A backend still on v0.5.x keeps every field it knows; the new ones are skipped."""
    sent = MatchResult(
        product_id="p1",
        matched=True,
        etm_url="u",
        etm_price_unit="м",
        etm_unit_conversions=[UnitConversion(name="км", multiplier=1000.0, source="etm")],
        key_parameters={"Ток": "16 А"},
        ai_analyses=[
            AnalysisRecord(
                candidate_url="c", validation_score=0.5, specs={"Ток": "16 А"}, price_unit="упак"
            )
        ],
    )
    old = _V05MatchResult().parse(bytes(sent))
    assert (old.product_id, old.matched, old.etm_url, old.etm_price_unit) == ("p1", True, "u", "м")
    assert old.etm_unit_conversions[0].multiplier == 1000.0
    record = old.ai_analyses[0]
    assert (record.candidate_url, record.price_unit) == ("c", "упак")
    assert record.validation_score == pytest.approx(0.5)


def test_new_consumer_reads_a_v05_message_as_empty() -> None:
    """An agent still on v0.5.x sends none of the new fields: they read as empty maps."""
    raw = bytes(
        _V05MatchResult(product_id="p1", ai_analyses=[_V05AnalysisRecord(candidate_url="c")])
    )
    got = MatchResult().parse(raw)
    assert got.key_parameters == {}
    assert got.ai_analyses[0].candidate_url == "c"
    assert got.ai_analyses[0].specs == {}


# ─── Site failure code (proxy unavailable) ───────────────────────────────────


def test_site_error_field_number_and_round_trip() -> None:
    # 16 is the multi-site contract's site_error: the same field, more codes later.
    assert _numbers(MatchResult)["site_error"] == 16
    sent = MatchResult(product_id="p1", error=True, site_error="proxy_unavailable")
    got = MatchResult().parse(bytes(sent))
    assert (got.error, got.site_error) == (True, "proxy_unavailable")
    assert MatchResult().parse(bytes(MatchResult(product_id="p1"))).site_error == ""


# ─── Candidate origin (structured page data, no spec names) ──────────────────


def test_candidate_origin_field_numbers() -> None:
    # 14 stays free for per-parameter verdicts (tender-apply plan §7).
    numbers = _numbers(AnalysisRecord)
    assert (numbers["country_code"], numbers["trademark"]) == (15, 16)
    assert 14 not in numbers.values()


def test_candidate_origin_round_trip() -> None:
    sent = MatchResult(
        product_id="p1",
        ai_analyses=[AnalysisRecord(candidate_url="c", country_code="CN", trademark="EKF")],
    )
    record = MatchResult().parse(bytes(sent)).ai_analyses[0]
    assert (record.country_code, record.trademark) == ("CN", "EKF")


def test_older_agent_sends_no_origin() -> None:
    """A record built before the origin fields reads as unknown: "" for both."""
    raw = bytes(
        _V05MatchResult(product_id="p1", ai_analyses=[_V05AnalysisRecord(candidate_url="c")])
    )
    record = MatchResult().parse(raw).ai_analyses[0]
    assert (record.country_code, record.trademark) == ("", "")


# ─── Why a product was not evaluated (TEN-164) ────────────────────────────────


def test_error_code_field() -> None:
    assert _numbers(MatchResult)["error_code"] == 18
    sent = MatchResult(product_id="p1", error=True, error_code="llm_failed")
    assert MatchResult().parse(bytes(sent)).error_code == "llm_failed"
    # An agent released before the field.
    assert MatchResult().parse(bytes(MatchResult(product_id="p1", error=True))).error_code == ""
