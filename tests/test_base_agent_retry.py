"""BaseAgent parse retry: an empty or unparsable reply calls the model again (opt-in)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.tracers.context import collect_runs
from pydantic import BaseModel
from tendermate_shared.agents.base import BaseAgent
from tendermate_shared.agents.config import GenerationConfig
from tendermate_shared.agents.input import AgentInput
from tendermate_shared.agents.parsing import StrictPydanticOutputParser, TruncatedReplyError

VALID = '{"value": "ok"}'
INVALID = '{"value": 25 мм²}'
FALLBACK = {"value": ""}


class _In(AgentInput):
    text: str

    def render_human(self) -> str:
        return self.text


class _Payload(BaseModel):
    value: str


class _JsonAgent(BaseAgent[_In, dict[str, str]]):
    parse_attempts = 3
    _parser = StrictPydanticOutputParser(pydantic_object=_Payload)

    def _system_prompt(self) -> str:
        return "sys"

    def _parse_response(self, response_text: str) -> dict[str, str]:
        return self._parser.parse(response_text).model_dump()

    def _on_parse_failure(self, exc: OutputParserException, response_text: str) -> dict[str, str]:
        return self._degrade(exc, response_text, context="t.parse", message="m", fallback=FALLBACK)


class _NoRetryAgent(_JsonAgent):
    """Default contract: one call, the parse error propagates (import-agent ensembles)."""

    parse_attempts = 1

    def _on_parse_failure(self, exc: OutputParserException, response_text: str) -> dict[str, str]:
        return BaseAgent._on_parse_failure(self, exc, response_text)


class _ValueErrorAgent(_JsonAgent):
    def _parse_response(self, response_text: str) -> dict[str, str]:
        raise ValueError("not a parser error")


def _model(*replies: str) -> MagicMock:
    """A sync + async model returning ``replies`` in order; records the messages of each call."""
    model = MagicMock()
    model.invoke.side_effect = [AIMessage(content=r) for r in replies]
    queue = [AIMessage(content=r) for r in replies]

    async def _ainvoke(messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        return queue.pop(0)

    model.ainvoke = MagicMock(side_effect=_ainvoke)
    return model


def _sent(model: MagicMock, n: int) -> list[BaseMessage]:
    return list(model.invoke.call_args_list[n].args[0])


def test_valid_reply_is_one_call() -> None:
    model = _model(VALID)

    assert _JsonAgent(model).run(_In(text="x")).data == {"value": "ok"}
    assert model.invoke.call_count == 1


def test_invalid_then_valid_retries_with_repair_turn() -> None:
    model = _model(INVALID, VALID)

    res = _JsonAgent(model).run(_In(text="x"))

    assert res.data == {"value": "ok"}
    second = _sent(model, 1)
    assert [m.type for m in second] == ["system", "human", "ai", "human"]
    assert second[2].content == INVALID
    assert "could not be parsed" in second[3].content
    assert "Expecting" in second[3].content  # the JSONDecodeError, not the whole reply


def test_empty_then_valid_resends_base_messages() -> None:
    model = _model("", VALID)

    assert _JsonAgent(model).run(_In(text="x")).data == {"value": "ok"}
    assert _sent(model, 1) == _sent(model, 0)
    assert len(_sent(model, 1)) == 2


def test_whitespace_reply_counts_as_empty() -> None:
    model = _model("   ", VALID)

    with patch("tendermate_shared.agents.base.metrics") as metrics:
        _JsonAgent(model).run(_In(text="x"))

    metrics.count.assert_called_once_with(
        "llm.parse_retry", 1, attributes={"agent": "_JsonAgent", "reason": "empty"}
    )
    assert len(_sent(model, 1)) == 2


def test_third_attempt_does_not_carry_first_bad_reply() -> None:
    model = _model('{"value": 1 a}', '{"value": 2 b}', VALID)

    assert _JsonAgent(model).run(_In(text="x")).data == {"value": "ok"}
    third = _sent(model, 2)
    assert len(third) == 4
    assert third[2].content == '{"value": 2 b}'


def test_all_attempts_fail_returns_fallback_and_reports_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _model(INVALID, "", "not json")

    with (
        patch("tendermate_shared.agents.base.report_handled_issue") as report,
        patch("tendermate_shared.agents.base.metrics") as metrics,
    ):
        res = _JsonAgent(model).run(_In(text="x"))

    assert res.data == FALLBACK
    assert model.invoke.call_count == 3
    report.assert_called_once()
    assert report.call_args.args == ("t.parse", "m")
    assert report.call_args.kwargs["reply_chars"] == len("not json")
    assert "not json" not in str(report.call_args)  # a reply holds tender texts
    assert report.call_args.kwargs["attempts"] == 3
    assert isinstance(report.call_args.kwargs["exc"], OutputParserException)
    names = [c.args[0] for c in metrics.count.call_args_list]
    assert names == ["llm.parse_retry", "llm.parse_retry", "llm.parse_failed"]
    assert [c.kwargs["attributes"].get("reason") for c in metrics.count.call_args_list[:2]] == [
        "invalid",
        "empty",
    ]
    assert caplog.text.count("parse failed attempt=") == 2


def test_retry_is_one_chain_run_with_n_llm_children() -> None:
    with collect_runs() as cb:
        res = _JsonAgent(FakeListChatModel(responses=[INVALID, VALID])).run(_In(text="x"))

    assert res.data == {"value": "ok"}
    (root,) = cb.traced_runs
    assert root.name == "_JsonAgent"
    assert [c.run_type for c in root.child_runs] == ["llm", "llm"]


async def test_arun_retries_and_falls_back() -> None:
    model = _model(INVALID, VALID)
    assert (await _JsonAgent(model).arun(_In(text="x"))).data == {"value": "ok"}
    second = list(model.ainvoke.call_args_list[1].args[0])
    assert [m.type for m in second] == ["system", "human", "ai", "human"]

    with patch("tendermate_shared.agents.base.report_handled_issue") as report:
        res = await _JsonAgent(_model("", "", "")).arun(_In(text="x"))
    assert res.data == FALLBACK
    report.assert_called_once()


async def test_arun_retry_is_one_chain_run() -> None:
    with collect_runs() as cb:
        await _JsonAgent(FakeListChatModel(responses=["", INVALID, VALID])).arun(_In(text="x"))

    (root,) = cb.traced_runs
    assert root.name == "_JsonAgent"
    assert [c.run_type for c in root.child_runs] == ["llm", "llm", "llm"]


def test_default_agent_raises_after_one_call() -> None:
    model = _model(INVALID, VALID)

    with (
        patch("tendermate_shared.agents.base.metrics") as metrics,
        pytest.raises(OutputParserException),
    ):
        _NoRetryAgent(model).run(_In(text="x"))

    assert model.invoke.call_count == 1
    metrics.count.assert_not_called()


async def test_arun_default_agent_raises_after_one_call() -> None:
    model = _model("", VALID)

    with pytest.raises(OutputParserException):
        await _NoRetryAgent(model).arun(_In(text="x"))

    assert model.ainvoke.call_count == 1


def test_non_parser_error_is_not_retried() -> None:
    model = _model(VALID, VALID)

    with pytest.raises(ValueError, match="not a parser error"):
        _ValueErrorAgent(model).run(_In(text="x"))

    assert model.invoke.call_count == 1


def test_gen_config_reaches_every_attempt() -> None:
    model = _model(INVALID, VALID)

    _JsonAgent(model).run(_In(text="x"), gen_config=GenerationConfig(temperature=0.3))

    assert [c.kwargs for c in model.invoke.call_args_list] == [{"temperature": 0.3}] * 2


def test_reply_text_skips_reasoning_blocks() -> None:
    reply = AIMessage(
        content=[
            {"type": "reasoning", "reasoning": "думаю"},
            {"type": "text", "text": VALID},
        ]
    )

    assert BaseAgent._reply_text(reply) == VALID
    assert type(BaseAgent._reply_text(reply)) is str


def test_reply_text_keeps_legacy_content_for_test_doubles() -> None:
    assert BaseAgent._reply_text(MagicMock(content="{}")) == "{}"
    assert BaseAgent._reply_text(MagicMock(content=None)) == ""


def test_repair_message_is_built_fresh_from_base() -> None:
    agent = _JsonAgent(MagicMock())
    base: list[BaseMessage] = [HumanMessage(content="a")]
    exc = OutputParserException("Invalid json output: x")

    out = agent._retry_messages(base, "bad", exc)

    assert len(base) == 1  # never mutated
    assert out[0] is base[0]
    assert "Invalid json output: x" in out[-1].content


def _cut(text: str) -> AIMessage:
    return AIMessage(content=text, response_metadata={"finish_reason": "length"})


def test_truncated_reply_is_not_retried() -> None:
    """The cut text is valid JSON here on purpose: finish_reason alone decides."""
    model = _model(VALID, VALID)
    model.invoke.side_effect = [_cut(VALID), AIMessage(content=VALID)]

    with patch("tendermate_shared.agents.base.report_handled_issue") as report:
        assert _JsonAgent(model).run(_In(text="x")).data == FALLBACK

    assert model.invoke.call_count == 1
    assert isinstance(report.call_args.kwargs["exc"], TruncatedReplyError)


async def test_arun_truncated_reply_raises_for_an_agent_without_a_fallback() -> None:
    async def _ainvoke(messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        return _cut('{"value": "o')

    model = MagicMock()
    model.ainvoke = MagicMock(side_effect=_ainvoke)

    with pytest.raises(TruncatedReplyError):
        await _NoRetryAgent(model).arun(_In(text="x"))
    assert model.ainvoke.call_count == 1


def test_repair_message_quotes_neither_the_reply_nor_a_link() -> None:
    model = _model('{"value": ["секрет"]}', VALID)

    _JsonAgent(model).run(_In(text="x"))

    repair = str(_sent(model, 1)[3].content)
    assert "value: Input should be a valid string" in repair
    assert "секрет" not in repair
    assert "http" not in repair


def test_langchain_parser_error_is_not_quoted_either() -> None:
    try:
        PydanticOutputParser(pydantic_object=_Payload).parse('{"value": ["секрет"]}')
    except OutputParserException as exc:
        assert BaseAgent._error_detail(exc) == "value: Input should be a valid string"


def test_safe_parse_does_not_repair_a_cut_reply() -> None:
    parser = PydanticOutputParser(pydantic_object=_Payload)
    assert parser.parse('{"value": "o') == _Payload(value="o")  # what LangChain does

    with patch("tendermate_shared.agents.base.report_handled_issue") as report:
        got = BaseAgent.safe_parse(parser, '{"value": "o', context="t", message="m", fallback=None)

    assert got is None
    assert report.call_args.kwargs["reply_chars"] == 12
