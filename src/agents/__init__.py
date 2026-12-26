"""Shared agent scaffolding (BaseAgent + typed I/O), consumed by the TenderMate LLM services."""

from __future__ import annotations

from tendermate_shared.agents.base import BaseAgent
from tendermate_shared.agents.budget import (
    LlmBudget,
    LlmBudgetCallback,
    LlmBudgetExceeded,
    check_llm_budgets,
    llm_budget,
)
from tendermate_shared.agents.config import GenerationConfig
from tendermate_shared.agents.input import AgentInput
from tendermate_shared.agents.parsing import (
    StrictPydanticOutputParser,
    TruncatedReplyError,
    is_truncated,
)
from tendermate_shared.agents.profile import AgentProfile, load_agent_profiles
from tendermate_shared.agents.result import AgentResult
from tendermate_shared.agents.untrusted import Fences

__all__ = [
    "AgentInput",
    "AgentProfile",
    "AgentResult",
    "BaseAgent",
    "Fences",
    "GenerationConfig",
    "LlmBudget",
    "LlmBudgetCallback",
    "LlmBudgetExceeded",
    "StrictPydanticOutputParser",
    "TruncatedReplyError",
    "check_llm_budgets",
    "is_truncated",
    "llm_budget",
    "load_agent_profiles",
]
