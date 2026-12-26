from __future__ import annotations

from datetime import datetime, timezone

import pytest
from tendermate_shared.agents.usage import TokenUsage, cost_usd

MILLION = 1_000_000
SATURDAY = datetime(2026, 12, 26, 2, 0, tzinfo=timezone.utc)
FRIDAY_PEAK = datetime(2026, 12, 25, 2, 0, tzinfo=timezone.utc)
FRIDAY_OFF_PEAK = datetime(2026, 12, 25, 4, 0, tzinfo=timezone.utc)


def test_cached_tokens_are_not_paid_twice() -> None:
    usage = TokenUsage(prompt=2 * MILLION, completion=MILLION, cached=MILLION, reasoning=MILLION)

    assert cost_usd("deepseek-v4-pro", usage, SATURDAY) == pytest.approx(0.022 + 0.66 + 1.98)
    assert cost_usd("deepseek-flash", usage, SATURDAY) == pytest.approx(0.003 + 0.15 + 0.60)


def test_peak_hours_cost_twice_on_weekdays_only() -> None:
    usage = TokenUsage(completion=MILLION)

    assert cost_usd("deepseek-v4-pro", usage, FRIDAY_PEAK) == pytest.approx(3.96)
    assert cost_usd("deepseek-v4-pro", usage, FRIDAY_OFF_PEAK) == pytest.approx(1.98)
    assert cost_usd("deepseek-v4-pro", usage, SATURDAY) == pytest.approx(1.98)


def test_unknown_model_has_no_cost() -> None:
    assert cost_usd("some-new-model", TokenUsage(prompt=1), SATURDAY) is None
