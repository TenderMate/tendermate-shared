"""A model's reply is parsed as it is: what is missing is never made up."""

from __future__ import annotations

import json

import pytest
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, field_validator
from tendermate_shared.agents.parsing import (
    StrictPydanticOutputParser,
    is_truncated,
    parse_strict,
)


class _Verdict(BaseModel):
    match: bool
    confidence: float
    reason: str = ""


class _Items(BaseModel):
    items: list[int] = Field(description="row numbers")


GOOD = '{"match": true, "confidence": 0.9, "reason": "ok"}'


@pytest.mark.parametrize(
    "text",
    [
        GOOD,
        f"  {GOOD}\n",
        f"```json\n{GOOD}\n```",
        f"```\n{GOOD}\n```",
        f"Here is the verdict:\n```json\n{GOOD}\n```\nDone.",
        f"```json\n{GOOD}",  # only the closing fence is missing
    ],
)
def test_a_whole_reply_is_accepted(text: str) -> None:
    assert parse_strict(_Verdict, text) == _Verdict(match=True, confidence=0.9, reason="ok")


def test_a_fence_or_a_line_break_inside_a_string_is_kept() -> None:
    assert parse_strict(_Verdict, '{"match": true, "confidence": 1, "reason": "a ``` b\nc"}') == (
        _Verdict(match=True, confidence=1, reason="a ``` b\nc")
    )


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "```json\n```",
        '{"match": true, "confidence": 0.95, "reason": "сов',  # LangChain reads a full verdict
        '{"match": true, "confidence": 0.9',
        '```json\n{"match": true, "confidence": 0.9, "rea',
        '{"match": true, "confidence": NaN}',
        '{"match": true}',
        "[]",
        "null",
        f"{GOOD} {GOOD}",
        "not json",
        "[" * 100_000,
    ],
)
def test_anything_else_is_an_error(text: str) -> None:
    with pytest.raises(OutputParserException):
        parse_strict(_Verdict, text)


@pytest.mark.parametrize("text", ["{}", '{"items": [', '{"items": [1, 2'])
def test_a_cut_list_is_not_an_empty_or_a_shorter_one(text: str) -> None:
    with pytest.raises(OutputParserException):
        parse_strict(_Items, text)


def test_the_error_does_not_carry_the_reply() -> None:
    for text in ('{"match": "секрет", "confidence": 1}', '{"match": true, "секрет'):
        with pytest.raises(OutputParserException) as caught:
            parse_strict(_Verdict, text)
        assert "секрет" not in str(caught.value)
        assert caught.value.__cause__ is None
        assert caught.value.__suppress_context__


def test_the_parser_keeps_langchains_format_instructions() -> None:
    parser = StrictPydanticOutputParser(pydantic_object=_Items)

    assert "row numbers" in parser.get_format_instructions()
    assert json.dumps(["items"]) in parser.get_format_instructions()  # required
    assert parser.parse('{"items": [1]}') == _Items(items=[1])
    with pytest.raises(OutputParserException):
        parser.parse('{"items": [1')


def test_is_truncated_reads_messages_only() -> None:
    assert not is_truncated(None)
    assert not is_truncated("length")


def test_a_validators_own_message_is_not_quoted() -> None:
    class Strict(BaseModel):
        url: str

        @field_validator("url")
        @classmethod
        def _check(cls, value: str) -> str:
            raise ValueError(f"{value} is bad")

    with pytest.raises(OutputParserException) as exc_info:
        parse_strict(Strict, '{"url": "secret text"}')
    assert "secret" not in str(exc_info.value)
    assert "url: value_error" in str(exc_info.value)
