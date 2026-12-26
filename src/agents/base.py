"""Shared agent scaffolding for the TenderMate LLM services.

The complete ``BaseAgent`` lives here — message contract, ``model`` property, :meth:`safe_parse`,
and the ONE entry point both services share: the synchronous :meth:`run` (plus its async twin
:meth:`arun`).

* ``tendermate-import-agent`` calls :meth:`run` directly inside its lexicon/extraction ensembles,
  running ``vote_n`` of them concurrently in a ``ThreadPoolExecutor``.
* ``tendermate-searching-agent`` awaits :meth:`arun` from its LangGraph nodes, so the model call
  never stalls the event loop while products run concurrently.

:meth:`run`/:meth:`arun` are traced as a LangChain run named after the agent class, with the model
call nested inside it, so any LangChain tracer (e.g. OpenInference → Phoenix) shows token counts
and latency per agent for whichever service runs them. Per-call sampling overrides
(temperature / top_p / top_k) travel in a :class:`GenerationConfig`.

An agent can opt in to retrying an empty or unparsable reply: with ``parse_attempts > 1`` and a
``_parse_response`` that raises ``OutputParserException``, the model is called again (the same
messages after an empty reply, the bad reply plus the parse error after an invalid one), and only
after the last attempt ``_on_parse_failure`` decides — raise (default) or a fallback via
:meth:`BaseAgent._degrade`, reported to Sentry once. A reply cut by the output token limit is a
parse failure that is never retried (``TruncatedReplyError``).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Generic, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableLambda
from tendermate_shared.agents.budget import check_llm_budgets
from tendermate_shared.agents.config import GenerationConfig
from tendermate_shared.agents.input import AgentInput
from tendermate_shared.agents.parsing import (
    TruncatedReplyError,
    error_detail,
    is_truncated,
    parse_strict,
)
from tendermate_shared.agents.result import AgentResult
from tendermate_shared.observability import metrics
from tendermate_shared.observability.sentry import report_handled_issue

logger = logging.getLogger(__name__)

TInput = TypeVar("TInput", bound=AgentInput)
TOutput = TypeVar("TOutput")

# Sent after an invalid reply, with the parser's error (not the whole reply: the model sees it as
# the previous assistant turn).
_REPAIR_PROMPT = (
    "Your previous reply could not be parsed: {error}. Reply again with ONLY the corrected JSON "
    "object: every key and every string value in double quotes, no markdown, no extra text."
)
_ERROR_DETAIL_CHARS = 300


class BaseAgent(ABC, Generic[TInput, TOutput]):
    """Abstract base for a LangChain-model agent returning a typed, parsed result.

    The message contract is enforced here: :meth:`run`/:meth:`arun` build their messages via
    :meth:`_build_messages`, so the ``SystemMessage`` always comes from :meth:`_system_prompt`
    (agent policy) and the ``HumanMessage`` is ALWAYS :meth:`AgentInput.render_human` (typed data) —
    never a raw string hand-rolled at the call site.

    Parse retry (opt-in): only ``OutputParserException`` from :meth:`_parse_response` is retried
    (``StrictPydanticOutputParser`` raises it for an empty reply, invalid or cut JSON and a schema
    error; LangChain's own ``PydanticOutputParser`` repairs cut JSON, so don't use it); any other
    exception propagates at once. API errors are retried by the chat model itself.
    """

    # Model calls per run when _parse_response raises OutputParserException (an empty or
    # unparsable reply). 1 = no retry, today's behaviour; JSON agents set 3.
    parse_attempts: ClassVar[int] = 1

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    @property
    def model(self) -> str:
        return getattr(
            self._model, "model_name", getattr(self._model, "model", type(self._model).__name__)
        )

    @abstractmethod
    def _system_prompt(self) -> str:
        """Return the system-prompt text (agent policy; independent of the input)."""
        ...

    @abstractmethod
    def _parse_response(self, response_text: str) -> TOutput:
        """Parse raw response text into the typed result (subclass decides whether to raise)."""
        ...

    def _build_messages(self, agent_input: TInput) -> list[BaseMessage]:
        """Build the full message list: system (policy) + human (typed data)."""
        return [
            SystemMessage(content=self._system_prompt()),
            HumanMessage(content=agent_input.render_human()),
        ]

    async def _acall_llm(self, messages: list[BaseMessage], **kwargs: Any) -> str:
        """Invoke the LangChain model asynchronously and return its text content.

        The LLM span (inputs, output, model name, token usage) comes from whichever LangChain
        tracer is active on ``model.ainvoke``. Use this from :meth:`arun` — never
        ``asyncio.to_thread(_call_llm)``.
        """
        check_llm_budgets()
        return self._whole_reply(await self._model.ainvoke(messages, **kwargs))

    async def arun(
        self, agent_input: TInput, *, gen_config: GenerationConfig | None = None
    ) -> AgentResult[TOutput]:
        """Async counterpart of :meth:`run` using ``model.ainvoke()`` — no thread pool needed.

        Searching-agent LangGraph nodes use this so LLM calls stay on the event
        loop without saturating the ``asyncio.to_thread`` 5-thread pool. Import-agent
        keeps using the synchronous :meth:`run` inside its ``ThreadPoolExecutor`` ensembles.
        (Named ``gen_config``, not ``config``, so it can't be confused with a LangChain
        ``RunnableConfig``.)
        """
        model_kwargs = gen_config.to_model_kwargs() if gen_config else {}

        async def _traced(inp: TInput) -> AgentResult[TOutput]:
            base = self._build_messages(inp)
            messages = base
            for attempt in range(1, self.parse_attempts + 1):
                response_text = ""
                try:
                    response_text = await self._acall_llm(messages, **model_kwargs)
                    self._log_call(messages, response_text)
                    return AgentResult(data=self._parse_response(response_text), model=self.model)
                except OutputParserException as exc:
                    if attempt == self.parse_attempts or isinstance(exc, TruncatedReplyError):
                        return AgentResult(data=self._give_up(exc, response_text), model=self.model)
                    self._note_retry(exc, response_text, attempt)
                    messages = self._retry_messages(base, response_text, exc)
            raise AssertionError("unreachable: parse_attempts must be >= 1")

        # A LangChain run (not a raw OTel span): it nests under the calling LangGraph node and
        # parents the model call, for any LangChain tracer.
        return await RunnableLambda(_traced, name=type(self).__name__).ainvoke(agent_input)

    def _call_llm(self, messages: list[BaseMessage], **kwargs: Any) -> str:
        """Invoke the LangChain model synchronously and return its text content.

        The LLM span (inputs, output, model name, token usage) comes from whichever LangChain
        tracer is active on ``model.invoke``. ``kwargs`` (e.g. a per-call ``temperature``) pass
        straight to the model.
        """
        check_llm_budgets()
        return self._whole_reply(self._model.invoke(messages, **kwargs))

    def run(
        self, agent_input: TInput, *, gen_config: GenerationConfig | None = None
    ) -> AgentResult[TOutput]:
        """Build messages, invoke the model synchronously, parse into the typed result.

        The single entry point for both services: import-agent calls it directly inside its
        ``ThreadPoolExecutor`` ensembles; searching-agent offloads it with ``asyncio.to_thread``
        from its async LangGraph nodes. ``gen_config`` (when given) carries per-call sampling
        overrides — temperature / top_p / top_k — forwarded to the model; import-agent uses it to
        run each vote at a different temperature. (Named ``gen_config``, not ``config``, so it
        can't be confused with a LangChain ``RunnableConfig``.)
        """
        model_kwargs = gen_config.to_model_kwargs() if gen_config else {}

        def _traced(inp: TInput) -> AgentResult[TOutput]:
            base = self._build_messages(inp)
            messages = base
            for attempt in range(1, self.parse_attempts + 1):
                response_text = ""
                try:
                    response_text = self._call_llm(messages, **model_kwargs)
                    self._log_call(messages, response_text)
                    return AgentResult(data=self._parse_response(response_text), model=self.model)
                except OutputParserException as exc:
                    if attempt == self.parse_attempts or isinstance(exc, TruncatedReplyError):
                        return AgentResult(data=self._give_up(exc, response_text), model=self.model)
                    self._note_retry(exc, response_text, attempt)
                    messages = self._retry_messages(base, response_text, exc)
            raise AssertionError("unreachable: parse_attempts must be >= 1")

        # See arun: a LangChain run named after the agent class, parenting the model call(s).
        return RunnableLambda(_traced, name=type(self).__name__).invoke(agent_input)

    @classmethod
    def _whole_reply(cls, response: Any) -> str:
        """The reply's text; raises TruncatedReplyError when the output limit cut it."""
        text = cls._reply_text(response)
        if is_truncated(response):
            raise TruncatedReplyError(
                f"the reply was cut by the output token limit after {len(text)} characters"
            )
        return text

    @staticmethod
    def _reply_text(response: Any) -> str:
        """The reply's text: only ``text`` blocks of a message (reasoning blocks are skipped)."""
        if isinstance(response, BaseMessage):
            return str(response.text)
        # Test doubles (e.g. MagicMock(content="{}")) are not messages: keep the content contract.
        content = getattr(response, "content", None)
        if content is None:
            return ""
        return content if isinstance(content, str) else str(content)

    @staticmethod
    def _error_detail(exc: OutputParserException) -> str:
        # LangChain's own parser repeats the whole reply in str(exc); its cause is the error itself.
        # It also appends a troubleshooting link, on a line of its own.
        detail = error_detail(exc.__cause__ or exc)
        return detail.split("\nFor troubleshooting", 1)[0].strip()[:_ERROR_DETAIL_CHARS]

    def _retry_messages(
        self, base: list[BaseMessage], response_text: str, exc: OutputParserException
    ) -> list[BaseMessage]:
        """Messages for the next attempt, always built from the original ones (never accumulated).

        An empty reply gives the model nothing to fix, so the same messages are sent again; an
        invalid one goes back as the assistant turn, followed by the parse error.
        """
        if not response_text.strip():
            return list(base)
        repair = _REPAIR_PROMPT.format(error=self._error_detail(exc))
        return [*base, AIMessage(content=response_text), HumanMessage(content=repair)]

    def _note_retry(self, exc: OutputParserException, response_text: str, attempt: int) -> None:
        """A failed non-last attempt: a WARNING line and a metric, never a Sentry event."""
        reason = "invalid" if response_text.strip() else "empty"
        logger.warning(
            "%s parse failed attempt=%d/%d reason=%s: %s",
            type(self).__name__,
            attempt,
            self.parse_attempts,
            reason,
            self._error_detail(exc),
        )
        metrics.count(
            "llm.parse_retry", 1, attributes={"agent": type(self).__name__, "reason": reason}
        )

    def _give_up(self, exc: OutputParserException, response_text: str) -> TOutput:
        if self.parse_attempts > 1:  # agents without a retry emit nothing new
            metrics.count("llm.parse_failed", 1, attributes={"agent": type(self).__name__})
        return self._on_parse_failure(exc, response_text)

    def _on_parse_failure(self, exc: OutputParserException, response_text: str) -> TOutput:
        """Result after the last attempt failed to parse. Default: raise (the caller drops it).

        Agents that degrade instead override it with :meth:`_degrade`.
        """
        raise exc

    def _degrade(
        self,
        exc: OutputParserException,
        response_text: str,
        *,
        context: str,
        message: str,
        fallback: TOutput,
        level: str = "warning",
    ) -> TOutput:
        """Report the final parse failure once and return ``fallback`` — the
        :meth:`_on_parse_failure` body of an agent that must not raise. The reply itself is not
        reported (it holds tender texts): it is in the LLM trace."""
        report_handled_issue(
            context,
            message,
            exc=exc,
            level=level,
            reply_chars=len(response_text),
            attempts=self.parse_attempts,
        )
        return fallback

    def _log_call(self, messages: list[BaseMessage], response_text: str) -> None:
        """Log one ``LLM ok`` line per call, plus the full transcript at DEBUG."""
        human = messages[-1].content if messages else ""
        input_chars = len(human) if isinstance(human, str) else len(str(human))
        logger.info(
            "LLM ok model=%s input_chars=%d output_chars=%d",
            self.model,
            input_chars,
            len(response_text),
        )
        if logger.isEnabledFor(logging.DEBUG):
            for i, msg in enumerate(messages):
                role = getattr(msg, "type", type(msg).__name__)
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                logger.debug("LLM input[%d] role=%s: %s", i, role, content)
            logger.debug("LLM output: %s", response_text)

    @staticmethod
    def safe_parse(
        parser: PydanticOutputParser,
        response_text: str,
        *,
        context: str,
        message: str,
        fallback: Any,
        level: str = "warning",
    ) -> Any:
        """Parse model output into ``parser``'s Pydantic object, strictly; never raise.

        The shared ``_parse_response`` body for agents that must degrade rather than crash: on any
        failure (cut JSON included: :func:`~tendermate_shared.agents.parsing.parse_strict` never
        repairs it) the issue is logged and forwarded to Sentry (without the reply) via
        :func:`~tendermate_shared.observability.sentry.report_handled_issue`, and ``fallback`` is
        returned. A ``@staticmethod`` so a tool-loop agent that mirrors the contract WITHOUT
        subclassing :class:`BaseAgent` can reuse the one implementation too.
        """
        try:
            return parse_strict(parser.pydantic_object, response_text)
        except Exception as exc:  # noqa: BLE001 — never-raise helper: any parse error → fallback
            report_handled_issue(
                context, message, exc=exc, level=level, reply_chars=len(response_text)
            )
            return fallback
