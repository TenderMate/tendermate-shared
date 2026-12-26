"""Token usage of one model call and what it costs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from langchain_core.outputs import LLMResult

_PER_TOKENS = 1_000_000


@dataclass(frozen=True)
class TokenUsage:
    """Tokens of one call. ``cached`` is a part of ``prompt``, ``reasoning`` of ``completion``."""

    prompt: int = 0
    completion: int = 0
    cached: int = 0
    reasoning: int = 0

    @property
    def total(self) -> int:
        return self.prompt + self.completion


def token_usage(response: LLMResult) -> TokenUsage:
    """Best-effort token counts across providers (all 0 when the provider reports none)."""
    for generations in response.generations:
        for generation in generations:
            usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
            if usage:
                return TokenUsage(
                    prompt=int(usage.get("input_tokens") or 0),
                    completion=int(usage.get("output_tokens") or 0),
                    cached=int((usage.get("input_token_details") or {}).get("cache_read") or 0),
                    reasoning=int((usage.get("output_token_details") or {}).get("reasoning") or 0),
                )
    raw = (response.llm_output or {}).get("token_usage") or {}
    return TokenUsage(
        prompt=int(raw.get("prompt_tokens") or 0),
        completion=int(raw.get("completion_tokens") or 0),
    )


@dataclass(frozen=True)
class _Price:
    """USD per 1M tokens, off-peak."""

    cached: float
    prompt: float
    completion: float


# https://api-docs.deepseek.com/quick_start/pricing, read on 2026-12-26.
_PRICES = {
    "deepseek-flash": _Price(cached=0.003, prompt=0.15, completion=0.60),
    "deepseek-v4-pro": _Price(cached=0.022, prompt=0.66, completion=1.98),
}
_PEAK_FACTOR = 2
_PEAK_HOURS_UTC = frozenset({1, 2, 3, 6, 7, 8, 9})  # 01:00-04:00 and 06:00-10:00, Monday-Friday


def has_price(model: str) -> bool:
    return model in _PRICES


def cost_usd(model: str, usage: TokenUsage, at: datetime | None = None) -> float | None:
    """List price of one call that ended ``at`` (default now); None for a model without a price.

    An estimate: Chinese public holidays are off-peak all day and are not known here.
    """
    price = _PRICES.get(model)
    if price is None:
        return None
    moment = (at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    peak = moment.weekday() < 5 and moment.hour in _PEAK_HOURS_UTC
    cost = (
        usage.cached * price.cached
        + max(0, usage.prompt - usage.cached) * price.prompt
        + usage.completion * price.completion
    ) / _PER_TOKENS
    return cost * _PEAK_FACTOR if peak else cost


__all__ = ["TokenUsage", "cost_usd", "has_price", "token_usage"]
