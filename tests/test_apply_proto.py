from __future__ import annotations

import dataclasses

import betterproto
import pytest
from tendermate_shared.grpc.tendermate.apply.v1 import (
    ApplicationPayload,
    ApplyEvent,
    ApplyServiceBase,
    ApplyServiceStub,
    Characteristic,
    ContractAccount,
    FillRequest,
    Finished,
    JournalEntry,
    Participant,
    Platform,
    Position,
    PreparePosition,
    Requisite,
    Screenshot,
    Signal,
    SignalApplyRequest,
    Stage,
)


def _numbers(message: type[betterproto.Message]) -> dict[str, int]:
    return {
        f.name: f.metadata["betterproto"].number
        for f in dataclasses.fields(message)  # type: ignore[arg-type]
    }


# The backend and the apply agent are released separately: a number must never change.
@pytest.mark.parametrize(
    ("message", "numbers"),
    [
        (
            FillRequest,
            {
                "job_id": 1,
                "via_extension": 2,
                "start_url": 3,
                "allowed_domains": 4,
                "payload": 5,
                "payload_sha256": 6,
                "expected_exit_ips": 7,
                "site_notes": 8,
                "deadline_at": 9,
                "lang": 10,
            },
        ),
        (
            ApplicationPayload,
            {
                "schema_version": 1,
                "platform": 2,
                "participant": 3,
                "contract_account": 4,
                "security": 5,
                "contract_price": 6,
                "declarations": 7,
                "positions": 8,
                "currency": 10,
            },
        ),
        # 2, 3 and 4 were inn / kpp / ogrn: reserved.
        (
            Participant,
            {
                "name": 1,
                "legal_address": 5,
                "postal_address": 6,
                "contacts": 7,
                "requisites": 8,
            },
        ),
        (ContractAccount, {"bank_name": 1, "requisites": 5}),
        (
            Requisite,
            {"code": 1, "labels": 2, "value": 3, "is_public": 4, "role": 5, "pattern": 6},
        ),
        (
            ApplyEvent,
            {"stage": 1, "field": 2, "shot": 3, "human": 4, "notes": 5, "done": 6, "journal": 7},
        ),
        (
            JournalEntry,
            {
                "seq": 1,
                "at": 2,
                "stage": 3,
                "tool": 4,
                "url": 5,
                "ref": 6,
                "locator": 7,
                "key": 8,
                "policy": 9,
                "result": 10,
                "snapshot_sha256": 11,
            },
        ),
        (
            PreparePosition,
            {
                "position_id": 1,
                "name": 2,
                "description": 3,
                "quantity": 4,
                "unit": 5,
                "key_parameters": 6,
                "candidate_specs": 7,
                "manual_overrides": 8,
                "candidate_country_code": 9,
                "candidate_trademark": 10,
            },
        ),
    ],
    ids=[
        "FillRequest",
        "ApplicationPayload",
        "Participant",
        "ContractAccount",
        "Requisite",
        "ApplyEvent",
        "JournalEntry",
        "PreparePosition",
    ],
)
def test_field_numbers(message: type[betterproto.Message], numbers: dict[str, int]) -> None:
    assert _numbers(message) == numbers


def test_payload_round_trip() -> None:
    sent = FillRequest(
        job_id="j1",
        start_url="https://etp.example/",
        payload=ApplicationPayload(
            schema_version=1,
            platform=Platform(code="mock", notice_number="0373", procedure="auction"),
            positions=[
                Position(
                    position_number=1,
                    name="Кабель",
                    quantity="6",
                    unit_price="100.50",
                    characteristics=[Characteristic(name="Сечение", values=["2,5", "4"])],
                    candidate_specs={"Сечение жилы": "2,5 мм²"},
                )
            ],
        ),
    )
    got = FillRequest().parse(bytes(sent))
    position = got.payload.positions[0]
    assert (position.quantity, position.unit_price) == ("6", "100.50")
    assert position.characteristics[0].values == ["2,5", "4"]
    assert position.candidate_specs == {"Сечение жилы": "2,5 мм²"}
    assert got.payload.platform.procedure == "auction"


def test_a_requisite_is_secret_until_said_public() -> None:
    # proto3: false is not on the wire, so an older sender's requisite reads as a secret.
    sent = ApplicationPayload(
        currency="RUB",
        participant=Participant(
            requisites=[Requisite(code="inn", labels=["ИНН"], value="1", is_public=True, role="id")]
        ),
        contract_account=ContractAccount(requisites=[Requisite(code="account", value="2")]),
    )
    got = ApplicationPayload().parse(bytes(sent))
    assert got == sent
    assert got.participant.requisites[0].is_public is True
    assert got.contract_account.requisites[0].is_public is False


def test_unset_prices_differ_from_empty() -> None:
    # optional: an unset price (the procedure has none) is not an empty string.
    got = ApplicationPayload().parse(bytes(ApplicationPayload(positions=[Position(name="x")])))
    assert got.contract_price is None
    assert got.positions[0].unit_price is None
    priced = ApplicationPayload(contract_price="0")
    assert ApplicationPayload().parse(bytes(priced)).contract_price == "0"


def test_event_is_one_of() -> None:
    event = ApplyEvent(done=Finished(status="filled", reason="verified", payload_sha256="ab"))
    got = ApplyEvent().parse(bytes(event))
    assert betterproto.which_one_of(got, "event") == ("done", got.done)
    shot = ApplyEvent().parse(bytes(ApplyEvent(shot=Screenshot(jpeg=b"\xff\xd8"))))
    assert shot.shot.jpeg == b"\xff\xd8"
    stage = ApplyEvent().parse(bytes(ApplyEvent(stage=Stage(stage="filling_positions", total=3))))
    assert betterproto.which_one_of(stage, "event")[0] == "stage"


def test_journal_event_round_trip() -> None:
    entry = JournalEntry(
        seq=7,
        at="2026-12-19T10:00:00.000+00:00",
        stage="filling",
        tool="fill",
        url="http://etp.example/***",
        locator="role=textbox[name=ИНН]",
        key="participant.inn",
        policy="allowed",
        result="ok",
        snapshot_sha256="ab",
    )
    got = ApplyEvent().parse(bytes(ApplyEvent(journal=entry)))
    assert betterproto.which_one_of(got, "event") == ("journal", got.journal)
    assert got.journal == entry


def test_signal_zero_is_unspecified() -> None:
    # A request without a signal must not read as «Я вошёл».
    assert SignalApplyRequest().parse(bytes(SignalApplyRequest(job_id="j"))).signal == 0
    assert Signal.UNSPECIFIED == 0  # betterproto drops the SIGNAL_ prefix
    assert Signal.LOGIN_DONE == 1


def test_service_shape() -> None:
    for name in ("fill_application", "cancel_apply", "signal_apply", "prepare_bid"):
        assert hasattr(ApplyServiceBase, name)
        assert hasattr(ApplyServiceStub, name)
    paths = set(ApplyServiceBase().__mapping__())
    assert "/tendermate.apply.v1.ApplyService/FillApplication" in paths


def test_prepare_position_origin_round_trip() -> None:
    sent = PreparePosition(position_id="p1", candidate_country_code="DE", candidate_trademark="ABB")
    got = PreparePosition().parse(bytes(sent))
    assert (got.candidate_country_code, got.candidate_trademark) == ("DE", "ABB")
    assert (
        PreparePosition().parse(bytes(PreparePosition(position_id="p1"))).candidate_trademark == ""
    )
