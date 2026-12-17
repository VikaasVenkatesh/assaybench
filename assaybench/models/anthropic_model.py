"""Claude models through the Anthropic SDK."""

from __future__ import annotations

import os
from typing import Any

from assaybench.models.base import ModelReply, ToolCall, ToolOutcome, Usage

MAX_TOKENS = 8000


class AnthropicModel:
    """A thin wrapper over ``client.messages.create`` with tool use."""

    def __init__(self, model_id: str, max_tokens: int = MAX_TOKENS) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the install extra
            raise RuntimeError(
                "the anthropic package is not installed; `pip install -e '.[anthropic]'`"
            ) from exc
        if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            # The SDK can also pick up an `ant auth login` profile, so this is a
            # warning in the error path rather than a hard failure here.
            pass
        self.name = model_id
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic()

    def begin_episode(self) -> None:
        """No per-episode state to reset for this provider."""

    def chat(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelReply:
        """Send one request to the Messages API."""
        kwargs: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
        response = self._client.messages.create(**kwargs)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                # Every tool_use block in the turn needs a tool_result next
                # message, so collect them all rather than just the first.
                raw_input = block.input
                tool_calls.append(
                    ToolCall(
                        name=str(block.name),
                        arguments=dict(raw_input) if isinstance(raw_input, dict) else {},
                        call_id=str(block.id),
                    )
                )

        usage = Usage(
            input_tokens=int(getattr(response.usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(response.usage, "output_tokens", 0) or 0),
            calls=1,
        )
        return ModelReply(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            raw_blocks=[block.model_dump() for block in response.content],
            usage=usage,
            stop_reason=str(response.stop_reason or ""),
        )

    def tool_result_message(
        self, reply: ModelReply, outcomes: list[ToolOutcome]
    ) -> list[dict[str, Any]]:
        """Append the assistant turn verbatim, then one tool_result per call."""
        return [
            {"role": "assistant", "content": reply.raw_blocks},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": outcome.call_id,
                        "content": outcome.text,
                        **({"is_error": True} if outcome.is_error else {}),
                    }
                    for outcome in outcomes
                ],
            },
        ]


__all__ = ["AnthropicModel"]
