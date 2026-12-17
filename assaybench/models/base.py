"""The model interface the agents talk to.

An agent sends a system prompt and a message list, and gets back either a tool
call or plain text, plus token usage. Everything provider-specific lives in a
subclass. Cost is reported only for models whose price is in ``PRICES_USD_PER_MTOK``;
for anything else the cost is ``None`` rather than a guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

#: Published list prices, US dollars per million tokens, as of 2026-12-16.
#: Used only to turn measured token counts into a cost estimate.
PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.00, 40.00),
}


@dataclass
class Usage:
    """Token counts and derived cost for one episode."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, other: Usage) -> None:
        """Accumulate another usage record in place."""
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls

    def cost_usd(self, model: str) -> float | None:
        """Estimated cost, or ``None`` when the model's price is unknown here."""
        price = PRICES_USD_PER_MTOK.get(model)
        if price is None:
            return None
        input_price, output_price = price
        return (self.input_tokens * input_price + self.output_tokens * output_price) / 1_000_000

    def as_dict(self, model: str) -> dict[str, Any]:
        """Serialise for the trace and the results file."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "calls": self.calls,
            "cost_usd": self.cost_usd(model),
            "cost_known": model in PRICES_USD_PER_MTOK,
        }


@dataclass
class ToolCall:
    """One tool call the model asked for."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""


@dataclass
class ToolOutcome:
    """What came back from running one tool call."""

    call_id: str
    text: str
    is_error: bool = False


@dataclass
class ModelReply:
    """One model turn: any text, zero or more tool calls, and usage.

    A turn can carry several tool calls: models issue them in parallel by
    default, and the API requires a ``tool_result`` for every one of them in the
    next message. Agents must therefore iterate ``tool_calls``, not just read
    the first.
    """

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_blocks: Any = None
    """Provider-native content, passed back verbatim on the next turn."""

    usage: Usage = field(default_factory=Usage)
    stop_reason: str = ""

    @property
    def is_tool_call(self) -> bool:
        """True when the model asked to call at least one tool."""
        return bool(self.tool_calls)

    @property
    def first_call(self) -> ToolCall | None:
        """The first tool call, for agents that only ever expect one."""
        return self.tool_calls[0] if self.tool_calls else None


@runtime_checkable
class ModelClient(Protocol):
    """What an agent needs from a model."""

    name: str

    def chat(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelReply:
        """Send one request and return the model's reply."""
        ...

    def tool_result_message(
        self, reply: ModelReply, outcomes: list[ToolOutcome]
    ) -> list[dict[str, Any]]:
        """Return the messages to append once the turn's tool calls are resolved.

        ``outcomes`` must hold one entry per call in ``reply.tool_calls``, in the
        same order, or the provider will reject the next request.
        """
        ...

    def begin_episode(self) -> None:
        """Reset any per-episode state. Agents call this before each episode."""
        ...


def build_model(spec: str) -> ModelClient:
    """Build a model client from ``provider:model-id``.

    ``fake:deterministic`` needs no API key and is what CI runs.
    """
    provider, _, model_id = spec.partition(":")
    if not model_id:
        provider, model_id = "anthropic", provider
    provider = provider.lower()

    if provider == "fake":
        from assaybench.models.fake import FakeModel

        return FakeModel(model_id or "deterministic")
    if provider == "anthropic":
        from assaybench.models.anthropic_model import AnthropicModel

        return AnthropicModel(model_id)
    if provider == "openai":
        from assaybench.models.openai_model import OpenAIModel

        return OpenAIModel(model_id)
    raise ValueError(f"unknown model provider {provider!r}; use anthropic:, openai: or fake:")


__all__ = [
    "PRICES_USD_PER_MTOK",
    "ModelClient",
    "ModelReply",
    "ToolCall",
    "ToolOutcome",
    "Usage",
    "build_model",
]
