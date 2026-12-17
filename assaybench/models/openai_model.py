"""OpenAI models through the official SDK.

Kept deliberately minimal: it exists so the harness is not single-provider, and
it converts the same tool schemas the environment publishes into OpenAI's
function-tool shape.

Untested against a live key in this repository's reported results, which were
produced with Claude. Treat it as a reference implementation of the interface.
"""

from __future__ import annotations

import json
from typing import Any

from assaybench.models.base import ModelReply, Usage

MAX_TOKENS = 8000


class OpenAIModel:
    """A thin wrapper over the Chat Completions API with function tools."""

    def __init__(self, model_id: str, max_tokens: int = MAX_TOKENS) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - depends on the install extra
            raise RuntimeError(
                "the openai package is not installed; `pip install -e '.[openai]'`"
            ) from exc
        self.name = model_id
        self.max_tokens = max_tokens
        self._client = OpenAI()

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            for tool in tools
        ]

    def begin_episode(self) -> None:
        """No per-episode state to reset for this provider."""

    def chat(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelReply:
        """Send one request to the Chat Completions API."""
        payload: dict[str, Any] = {
            "model": self.name,
            "max_completion_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system}, *messages],
        }
        if tools:
            payload["tools"] = self._convert_tools(tools)
        response = self._client.chat.completions.create(**payload)
        choice = response.choices[0]
        message = choice.message

        tool_name: str | None = None
        tool_arguments: dict[str, Any] = {}
        tool_call_id = ""
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            call = calls[0]
            tool_name = call.function.name
            tool_call_id = call.id
            try:
                parsed = json.loads(call.function.arguments or "{}")
                tool_arguments = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                tool_arguments = {}

        usage_obj = response.usage
        usage = Usage(
            input_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
            calls=1,
        )
        return ModelReply(
            text=(message.content or "").strip(),
            tool_name=tool_name,
            tool_arguments=tool_arguments,
            tool_call_id=tool_call_id,
            raw_blocks=message.model_dump(),
            usage=usage,
            stop_reason=str(choice.finish_reason or ""),
        )

    def tool_result_message(self, reply: ModelReply, result_text: str) -> list[dict[str, Any]]:
        """Append the assistant turn, then the tool result message."""
        return [
            reply.raw_blocks,
            {"role": "tool", "tool_call_id": reply.tool_call_id, "content": result_text},
        ]


__all__ = ["OpenAIModel"]
