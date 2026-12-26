"""The budget through real LangChain models: the callback has to stop the call, not to log."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from tendermate_shared.agents import AgentInput, BaseAgent
from tendermate_shared.agents.budget import (
    LlmBudget,
    LlmBudgetCallback,
    LlmBudgetExceeded,
    llm_budget,
)
from tendermate_shared.observability import metrics


class _Model(BaseChatModel):
    """Every call uses 100 tokens."""

    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *_: Any, **__: Any) -> ChatResult:
        self.calls += 1
        message = AIMessage(
            "ok", usage_metadata={"input_tokens": 60, "output_tokens": 40, "total_tokens": 100}
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def _model() -> _Model:
    return _Model(callbacks=[LlmBudgetCallback()])


def test_calls_stop_once_the_budget_is_spent() -> None:
    model = _model()

    with llm_budget(LlmBudget("job", 150)) as budget:
        model.invoke("a")
        model.invoke("b")  # started below the limit: goes over it
        with pytest.raises(LlmBudgetExceeded, match="job is spent: 200 of 150"):
            model.invoke("c")

    assert (model.calls, budget.spent) == (2, 200)


def test_no_budget_no_limit() -> None:
    model = _model()
    for _ in range(5):
        model.invoke("a")
    assert model.calls == 5


async def test_parallel_tasks_have_their_own_budgets() -> None:
    model = _model()

    async def job(calls: int) -> int:
        with llm_budget(LlmBudget("job", 10_000)) as budget:
            for _ in range(calls):
                await model.ainvoke("a")
                await asyncio.sleep(0)
            return budget.spent

    assert await asyncio.gather(job(1), job(3)) == [100, 300]


async def test_an_inner_budget_counts_towards_the_outer_one() -> None:
    model = _model()

    with llm_budget(LlmBudget("job", 250)) as outer:
        for _ in range(2):
            with llm_budget(LlmBudget("product", 100)):
                await model.ainvoke("a")
                with pytest.raises(LlmBudgetExceeded) as caught:
                    await model.ainvoke("a")
                assert caught.value.scope == "product"
        await model.ainvoke("a")
        with pytest.raises(LlmBudgetExceeded) as caught:
            await model.ainvoke("a")
        assert caught.value.scope == "job"

    assert outer.spent == 300


def test_threads_that_copy_the_context_share_the_budget() -> None:
    model = _model()

    with llm_budget(LlmBudget("document", 100_000)) as budget, ThreadPoolExecutor(8) as pool:
        futures = [
            pool.submit(contextvars.copy_context().run, model.invoke, "a") for _ in range(50)
        ]
        for future in futures:
            future.result()

    assert budget.spent == 5_000


def test_a_budget_needs_a_limit() -> None:
    with pytest.raises(ValueError, match="positive"):
        LlmBudget("job", 0)


@pytest.fixture
def spent(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    monkeypatch.setattr(metrics, "distribution", mock)
    return mock


def _recorded(spent: MagicMock) -> list[tuple[Any, ...]]:
    assert all(c.args[0] == "llm.budget.spent" for c in spent.call_args_list)
    assert all(c.kwargs["unit"] == "token" for c in spent.call_args_list)
    return [(c.args[1], *c.kwargs["attributes"].values()) for c in spent.call_args_list]


def test_a_budget_without_a_limit_only_measures(spent: MagicMock) -> None:
    model = _model()

    with llm_budget(LlmBudget("document")):
        for _ in range(5):
            model.invoke("a")

    assert model.calls == 5
    assert _recorded(spent) == [(500, "document", "false")]


def test_what_was_spent_is_recorded_when_the_work_fails(spent: MagicMock) -> None:
    model = _model()

    with (
        pytest.raises(LlmBudgetExceeded),
        llm_budget(LlmBudget("job")),
        llm_budget(LlmBudget("product", 100)),
    ):
        model.invoke("a")
        model.invoke("a")

    assert _recorded(spent) == [(100, "product", "true"), (100, "job", "false")]


def test_going_over_with_the_last_call_is_not_exceeded(spent: MagicMock) -> None:
    with llm_budget(LlmBudget("job", 100)):
        _model().invoke("a")

    assert _recorded(spent) == [(100, "job", "false")]


class _Runs(BaseCallbackHandler):
    """A tracer: it is called before the budget callback and needs the end of every run."""

    run_inline = True

    def __init__(self) -> None:
        self.open: set[Any] = set()

    def on_chat_model_start(self, *_: Any, run_id: Any, **__: Any) -> None:
        self.open.add(run_id)

    def on_llm_end(self, *_: Any, run_id: Any, **__: Any) -> None:
        self.open.discard(run_id)

    def on_llm_error(self, *_: Any, run_id: Any, **__: Any) -> None:
        self.open.discard(run_id)


class _Agent(BaseAgent[AgentInput, str]):
    def _system_prompt(self) -> str:
        return "s"

    def _parse_response(self, response_text: str) -> str:
        return response_text


class _Input(AgentInput):
    def render_human(self) -> str:
        return "h"


async def test_a_refused_agent_call_leaves_no_open_run() -> None:
    runs = _Runs()
    model = _Model(callbacks=[runs, LlmBudgetCallback()])
    agent = _Agent(model)

    with llm_budget(LlmBudget("document", 100)):
        assert agent.run(_Input()).data == "ok"
        with pytest.raises(LlmBudgetExceeded):
            agent.run(_Input())
        with pytest.raises(LlmBudgetExceeded):
            await agent.arun(_Input())

    assert model.calls == 1
    assert not runs.open


async def test_a_block_closed_from_another_context_does_not_raise(spent: MagicMock) -> None:
    async def stream() -> AsyncIterator[int]:
        with llm_budget(LlmBudget("job")):
            yield 1

    events = stream()
    await asyncio.create_task(anext(events))
    await asyncio.create_task(events.aclose())

    assert _recorded(spent) == [(0, "job", "false")]
