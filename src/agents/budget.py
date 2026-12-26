"""Token budget of one unit of work (a search job, one position, a document, a fill job).

The budget lives in a contextvar, so the calls of parallel asyncio tasks and of thread pools that
copy the context count towards the budget of their own job, and nothing has to be passed through
the agents:

    with llm_budget(LlmBudget("search_job", 5_000_000)):
        with llm_budget(LlmBudget("search_product", 300_000)):  # counts towards both
            await agent.arun(...)

``LlmBudgetCallback`` on the chat model does the rest: it refuses a call once a budget is spent
and adds what each call used. The usage is known only after a call, so calls already in flight go
over the limit, and a call that failed or was cancelled reports nothing.

A budget without ``max_tokens`` only measures. At the end of its block every budget records what it
spent as the metric ``llm.budget.spent{scope, exceeded}``: the numbers to choose a limit from
(``exceeded``: a call was refused, not only that the last one went over). Close the block after
its tasks and threads are done: what they use later is not in the metric.

Enter a budget in the coroutine or thread that does the work, not in an async generator: its caller
would run under the budget too, between the items.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from tendermate_shared.agents.usage import TokenUsage, token_usage
from tendermate_shared.observability import metrics


class LlmBudgetExceeded(Exception):
    """The budget is spent: no further model call is made. Retrying cannot help."""

    def __init__(self, scope: str, spent: int, max_tokens: int) -> None:
        super().__init__(f"LLM budget of {scope} is spent: {spent} of {max_tokens} tokens")
        self.scope = scope


class LlmBudget:
    """Tokens (prompt + completion) one unit of work may use; without ``max_tokens`` they are only
    counted. ``scope`` is a metric label: the kind of work, never an id. Thread-safe."""

    def __init__(self, scope: str, max_tokens: int | None = None) -> None:
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.scope = scope
        self.max_tokens = max_tokens
        self._spent = 0
        self._refused = False
        self._lock = threading.Lock()

    @property
    def spent(self) -> int:
        return self._spent

    @property
    def exceeded(self) -> bool:
        """A call was refused because the budget is spent."""
        return self._refused

    def add(self, usage: TokenUsage) -> None:
        with self._lock:
            self._spent += usage.total

    def check(self) -> None:
        """Raises LlmBudgetExceeded once the budget is spent."""
        if self.max_tokens is not None and self._spent >= self.max_tokens:
            self._refused = True
            raise LlmBudgetExceeded(self.scope, self._spent, self.max_tokens)


# The budgets of the current context, the outermost first.
_budgets: ContextVar[tuple[LlmBudget, ...]] = ContextVar("llm_budgets", default=())


@contextmanager
def llm_budget(budget: LlmBudget) -> Iterator[LlmBudget]:
    """Count the model calls of this block towards ``budget``, and towards the outer ones too."""
    token = _budgets.set((*_budgets.get(), budget))
    try:
        yield budget
    finally:
        # Closed from another context (a cancelled stream) reset() raises ValueError, which would
        # hide why the block ended.
        with suppress(ValueError):
            _budgets.reset(token)
        metrics.distribution(
            "llm.budget.spent",
            budget.spent,
            unit="token",
            attributes={
                "scope": budget.scope,
                "exceeded": "true" if budget.exceeded else "false",
            },
        )


def check_llm_budgets() -> None:
    """Raises LlmBudgetExceeded when a budget of the current context is spent."""
    for budget in _budgets.get():
        budget.check()


class LlmBudgetCallback(BaseCallbackHandler):
    """Attach to a chat model, before its telemetry callback. Does nothing without a budget.

    A refusal here comes after the tracer has opened the run, and LangChain never closes it: the
    prompt stays in the tracer's memory. So ``BaseAgent`` asks :func:`check_llm_budgets` before it
    calls the model; the callback is for the calls a tool loop makes itself.
    """

    # Without raise_error LangChain logs the exception and makes the call anyway.
    raise_error = True
    # On the event loop, not in an executor: the check must finish before the call starts.
    run_inline = True

    def on_chat_model_start(self, serialized: Any, messages: Any, **_: Any) -> None:
        check_llm_budgets()

    def on_llm_start(self, serialized: Any, prompts: Any, **_: Any) -> None:
        check_llm_budgets()

    def on_llm_end(self, response: LLMResult, **_: Any) -> None:
        if budgets := _budgets.get():
            usage = token_usage(response)
            for budget in budgets:
                budget.add(usage)


__all__ = [
    "LlmBudget",
    "LlmBudgetCallback",
    "LlmBudgetExceeded",
    "check_llm_budgets",
    "llm_budget",
]
