"""Strict parsing of a model's JSON reply.

LangChain's ``PydanticOutputParser`` repairs a cut reply: ``{"match": true, "rea`` becomes a
verdict and ``{"items": [`` an empty list, so a truncated answer looks like a real one. The parsers
here never repair: a reply is one complete JSON object, or an ``OutputParserException``.

Error texts never quote the reply (it holds tender texts and page contents): they go to the logs,
to Sentry and back to the model.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import Generation
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_FENCE = "```"
_MAX_LISTED_ERRORS = 5


class TruncatedReplyError(OutputParserException):
    """The model stopped at its output limit (``finish_reason="length"``), so the reply is cut.

    Never retried: the same request under the same limit is cut again, and is paid for again.
    """


def is_truncated(message: Any) -> bool:
    """The reply was cut by the output token limit."""
    return (
        isinstance(message, BaseMessage)
        and message.response_metadata.get("finish_reason") == "length"
    )


def _unfence(text: str) -> str:
    """The body of a markdown code block (prose around it is dropped), else the text itself."""
    text = text.strip()
    if text.startswith(("{", "[")) or _FENCE not in text:
        return text
    body = text.split(_FENCE, 1)[1]
    if _FENCE in body:
        body = body.rsplit(_FENCE, 1)[0]
    return body.strip().removeprefix("json").strip()


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


_OWN_MESSAGES = frozenset({"value_error", "assertion_error"})


def error_detail(exc: BaseException) -> str:
    """What is wrong with a reply, without quoting it."""
    if isinstance(exc, ValidationError):
        errors = exc.errors(include_url=False, include_context=False, include_input=False)
        listed = "; ".join(
            f"{'.'.join(str(part) for part in e['loc']) or 'reply'}: "
            # A validator of ours may have quoted the value in its own message.
            f"{e['type'] if e['type'] in _OWN_MESSAGES else e['msg']}"
            for e in errors[:_MAX_LISTED_ERRORS]
        )
        more = len(errors) - _MAX_LISTED_ERRORS
        return f"{listed} (+{more} more)" if more > 0 else listed
    return str(exc)


def parse_strict(model: type[T], text: str) -> T:
    """``text`` as ``model``: complete JSON (a markdown fence is allowed) that fits the schema.

    Raises:
        OutputParserException: empty reply, invalid or cut JSON, NaN / Infinity, wrong schema.
    """
    body = _unfence(text)
    if not body:
        raise OutputParserException("the reply is empty")
    try:
        # strict=False: a raw line break inside a string is a typo, not a missing part.
        data = json.loads(body, strict=False, parse_constant=_reject_constant)
        return model.model_validate(data)
    # `from None`: both errors carry the reply itself (`doc`, `input_value`).
    except (ValueError, RecursionError) as exc:  # JSONDecodeError and ValidationError included
        raise OutputParserException(error_detail(exc)) from None


class StrictPydanticOutputParser(PydanticOutputParser[T]):
    """``PydanticOutputParser`` (same format instructions) that never repairs a broken reply."""

    def parse_result(self, result: list[Generation], *, partial: bool = False) -> T | None:
        if partial:  # a stream asks for what it has so far
            return super().parse_result(result, partial=True)
        return parse_strict(self.pydantic_object, result[0].text)


__all__ = [
    "StrictPydanticOutputParser",
    "TruncatedReplyError",
    "error_detail",
    "is_truncated",
    "parse_strict",
]
