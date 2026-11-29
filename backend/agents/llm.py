"""Single LLM entry point so every architecture uses the same model, key and cost accounting."""
from __future__ import annotations

import math
import os
import threading
import time
import logging
from dataclasses import dataclass, field

import litellm

logger = logging.getLogger(__name__)

# Anthropic via LiteLLM. Override with LLM_MODEL (e.g. "anthropic/claude-sonnet-5-5").
DEFAULT_MODEL = "anthropic/claude-haiku-4-5-20251001"


def llm_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY"))


def model_name() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_MODEL)


def _price_per_token() -> tuple[float, float]:
    """(input, output) USD per token. Defaults are Claude Haiku 4.5 list prices ($1 / $5 per MTok)."""
    inp = float(os.getenv("LLM_INPUT_COST_PER_MTOK", "1.0")) / 1_000_000
    out = float(os.getenv("LLM_OUTPUT_COST_PER_MTOK", "5.0")) / 1_000_000
    return inp, out


@dataclass
class Usage:
    """Accumulated compute for one task: the quantities the research compares across architectures."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost += other.cost


@dataclass
class ChatResult:
    text: str
    usage: Usage = field(default_factory=Usage)
    skipped: bool = False  # True when a TokenBudget had no room for this call (no model call was made)


class TokenBudget:
    """Hard per-question cap on TOTAL tokens (input + output) shared by every call of one architecture run.

    Each call reserves an equal share of what is still unreserved (remaining // calls left), so parallel calls
    split evenly and unused tokens roll over to later calls. Its output cap is that share minus its estimated
    input. A call whose input alone leaves under MIN_OUTPUT tokens is skipped, not sent.
    """
    MIN_OUTPUT = 64

    def __init__(self, total: int, calls: int):
        self.total, self.remaining, self.calls_left = total, total, calls
        self.used = 0
        self._lock = threading.Lock()

    def reserve(self, est_input: int, max_tokens: int) -> tuple[int, int]:
        """(output cap, tokens reserved); (0, 0) means skip the call."""
        with self._lock:
            share = self.remaining // max(self.calls_left, 1)
            self.calls_left -= 1
            out = min(max_tokens, share - est_input)
            if out < self.MIN_OUTPUT:
                return 0, 0
            self.remaining -= est_input + out
            return out, est_input + out

    def settle(self, reserved: int, used: int) -> None:
        with self._lock:
            self.remaining += reserved - used
            self.used += used


def estimate_input_tokens(system: str, user: str) -> int:
    """Conservative input-token estimate. LiteLLM undercounts Claude input by 5-17% (measured), hence the margin."""
    n = litellm.token_counter(model=model_name(), messages=[{"role": "system", "content": system},
                                                            {"role": "user", "content": user}])
    return math.ceil(n * INPUT_ESTIMATE_MARGIN) + 16


INPUT_ESTIMATE_MARGIN = float(os.getenv("LLM_INPUT_ESTIMATE_MARGIN", "1.2"))


def chat(system: str, user: str, temperature: float = 0.0, max_tokens: int = 1024,
         budget: TokenBudget | None = None) -> ChatResult:
    """One model call. Raises on failure (callers must not hide errors, or benchmarks get silently skewed).
    With a budget, the output cap comes from the budget and the call may be skipped (ChatResult.skipped)."""
    reserved = 0
    if budget is not None:
        max_tokens, reserved = budget.reserve(estimate_input_tokens(system, user), max_tokens)
        if not max_tokens:
            return ChatResult(text="", skipped=True)
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            response = litellm.completion(
                model=model_name(),
                api_key=os.getenv("LLM_API_KEY"),
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            break
        except (litellm.RateLimitError, litellm.ServiceUnavailableError, litellm.APIConnectionError) as e:
            last_exc = e
            wait = 2 ** attempt
            logger.warning(f"Transient LLM error ({type(e).__name__}); retrying in {wait}s")
            time.sleep(wait)
    else:
        raise last_exc  # type: ignore[misc]

    u = response.usage
    in_tok = getattr(u, "prompt_tokens", 0) or 0
    out_tok = getattr(u, "completion_tokens", 0) or 0
    in_price, out_price = _price_per_token()
    usage = Usage(calls=1, input_tokens=in_tok, output_tokens=out_tok,
                  cost=in_tok * in_price + out_tok * out_price)
    if budget is not None:
        budget.settle(reserved, in_tok + out_tok)
    return ChatResult(text=response.choices[0].message.content or "", usage=usage)
