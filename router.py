from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_MODEL = "sarvam-105b"
DEEPSEEK_MODEL = "deepseekv4.1-flash-1017"
GLM_MODEL = "glm5.3-flash"

# Rates as configured Dec 2026 — verify against Sarvam pricing before quoting.
# INR per 1M tokens: (input_inr, output_inr)
MODEL_COSTS_INR_PER_1M: dict[str, tuple[float, float]] = {
    DEFAULT_MODEL: (10.0, 25.0),
    DEEPSEEK_MODEL: (14.0, 55.0),
    GLM_MODEL: (13.5, 45.0),
}

FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
    DEFAULT_MODEL: (DEFAULT_MODEL, GLM_MODEL, DEEPSEEK_MODEL),
    GLM_MODEL: (GLM_MODEL, DEEPSEEK_MODEL, DEFAULT_MODEL),
    DEEPSEEK_MODEL: (DEEPSEEK_MODEL, GLM_MODEL, DEFAULT_MODEL),
}

_CODE_OR_MATH_RE = re.compile(
    r"(```|\b(def|class|async def|select|create table|import|debug|refactor|"
    r"algorithm|big-o|complexity|sql|regex|prove|derive|theorem|equation|"
    r"concurrency|deadlock|distributed|kubernetes|terraform|security|"
    r"vulnerability|race condition|optimize|implement|stack trace|traceback)\b)",
    re.IGNORECASE,
)

_ANALYSIS_RE = re.compile(
    r"\b(compare|contrast|tradeoff|trade-off|architecture|system design|"
    r"analyze|analyse|evaluate|step by step|step-by-step|strategy|roadmap|"
    r"critique|pros and cons|json schema|multi-step|design a)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    model: str
    reason: str


def route_prompt(prompt: str) -> RouteDecision:
    """Rule-based router: easy prompts -> sarvam-105b, hard prompts -> stronger flash models."""
    text = prompt.strip()

    if match := _CODE_OR_MATH_RE.search(text):
        token = match.group(0).strip()
        return RouteDecision(
            model=DEEPSEEK_MODEL,
            reason=f"Hard prompt (code/reasoning trigger: '{token}') -> {DEEPSEEK_MODEL}",
        )

    word_count = len(text.split())
    if len(text) >= 280 or word_count >= 50:
        return RouteDecision(
            model=GLM_MODEL,
            reason=f"Hard prompt (length {len(text)} chars, {word_count} words) -> {GLM_MODEL}",
        )

    if match := _ANALYSIS_RE.search(text):
        token = match.group(0).strip()
        return RouteDecision(
            model=GLM_MODEL,
            reason=f"Hard prompt (analytical trigger: '{token}') -> {GLM_MODEL}",
        )

    if text.count("?") >= 2:
        return RouteDecision(
            model=GLM_MODEL,
            reason=f"Hard prompt (multi-question query) -> {GLM_MODEL}",
        )

    return RouteDecision(
        model=DEFAULT_MODEL,
        reason=f"Easy prompt (short/direct query) -> {DEFAULT_MODEL}",
    )


def fallback_chain(primary_model: str) -> tuple[str, ...]:
    """Return ordered model fallback chain starting with primary_model."""
    if primary_model in FALLBACK_CHAINS:
        return FALLBACK_CHAINS[primary_model]
    raise ValueError(f"Unknown model: {primary_model}")


def calculate_cost_inr(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute request cost in INR from per-1M token pricing."""
    if model not in MODEL_COSTS_INR_PER_1M:
        raise ValueError(f"Unknown model: {model}")
    in_rate, out_rate = MODEL_COSTS_INR_PER_1M[model]
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
