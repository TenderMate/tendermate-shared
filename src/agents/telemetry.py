"""LangChain callback that turns every chat-model call into metrics (Sentry + tm-obs) + logs.

Each service attaches one per model in its registry (``llm/registry.py``:
``model.callbacks = [LlmTelemetryCallback(key, provider, model)]``), so every agent and the ReAct
tool loop are covered regardless of provider, and both agents report the same ``llm.*`` metrics
(the LLM dashboard reads them). Safe from pipeline threads: one dict op per call, OTel and Sentry
metrics are thread-safe.
"""

from __future__ import annotations

import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from tendermate_shared.agents.parsing import is_truncated
from tendermate_shared.agents.usage import cost_usd, has_price, token_usage
from tendermate_shared.observability import metrics

logger = logging.getLogger(__name__)


class LlmTelemetryCallback(BaseCallbackHandler):
    """Emit ``llm.call`` count/duration, token usage and cost per agent; log every failed call."""

    # Metrics/logging are non-blocking — run on the event loop, not in a thread executor.
    run_inline = True

    def __init__(self, agent: str, provider: str, model: str) -> None:
        self._attrs = {"agent": agent, "provider": provider, "model": model}
        self._started: dict[UUID, float] = {}
        if not has_price(model):
            logger.warning("no price for model %s: the llm.cost of agent %s is off", model, agent)

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[Any]], *, run_id: UUID, **_: Any
    ) -> None:
        self._started[run_id] = time.monotonic()

    def on_llm_start(
        self, serialized: dict[str, Any], prompts: list[str], *, run_id: UUID, **_: Any
    ) -> None:
        self._started[run_id] = time.monotonic()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **_: Any) -> None:
        elapsed = self._elapsed(run_id)
        attributes = {**self._attrs, "result": "ok"}
        metrics.count("llm.call", 1, attributes=attributes)
        if elapsed is not None:
            metrics.distribution("llm.call.duration", elapsed, unit="second", attributes=attributes)
        if any(
            is_truncated(getattr(g, "message", None)) for gs in response.generations for g in gs
        ):
            metrics.count("llm.truncated", 1, attributes=self._attrs)
        self._record_usage(response)

    def _record_usage(self, response: LLMResult) -> None:
        usage = token_usage(response)
        if usage.prompt:
            metrics.distribution("llm.tokens.prompt", usage.prompt, attributes=self._attrs)
            # 0 is recorded too: without it the share of cached tokens cannot be computed.
            metrics.distribution("llm.tokens.cached", usage.cached, attributes=self._attrs)
        if usage.completion:
            metrics.distribution("llm.tokens.completion", usage.completion, attributes=self._attrs)
        if usage.reasoning:
            metrics.distribution("llm.tokens.reasoning", usage.reasoning, attributes=self._attrs)
        cost = cost_usd(self._attrs["model"], usage)
        if cost:
            metrics.count("llm.cost", cost, attributes=self._attrs)  # USD

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **_: Any) -> None:
        elapsed = self._elapsed(run_id)
        if not isinstance(error, Exception):
            # asyncio.CancelledError or a service's own: the job was stopped, the model is fine.
            metrics.count("llm.call", 1, attributes={**self._attrs, "result": "cancelled"})
            return
        attributes = {**self._attrs, "result": "error", "error_type": type(error).__name__}
        metrics.count("llm.call", 1, attributes=attributes)
        if elapsed is not None:
            metrics.distribution("llm.call.duration", elapsed, unit="second", attributes=attributes)
        # Auth/quota/rate-limit errors from the provider land here first; agents may swallow them.
        logger.warning(
            "LLM call failed agent=%s model=%s after %s: %s: %s",
            self._attrs["agent"],
            self._attrs["model"],
            f"{elapsed:.1f}s" if elapsed is not None else "?",
            type(error).__name__,
            error,
        )

    def _elapsed(self, run_id: UUID) -> float | None:
        started = self._started.pop(run_id, None)
        return None if started is None else time.monotonic() - started
