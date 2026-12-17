"""A deterministic fake model, so the whole loop is testable without an API key.

It is not an attempt at a good agent. It follows a fixed script: look at the
targets, page the rows for whichever target the prompt names, then answer
"unsupported" citing the first identifier it saw. That exercises reset, tool
dispatch, pagination, grounding and termination, and it gives CI a stable
trajectory to assert on.

Passing ``script`` replaces the behaviour with an explicit list of turns, which
is how the unit tests drive specific paths. A turn is either one ``(tool,
arguments)`` pair or a list of them, so a scripted turn can issue parallel tool
calls the way a real model does.
"""

from __future__ import annotations

import re
from typing import Any

from assaybench.models.base import ModelReply, ToolCall, ToolOutcome, Usage

CHEMBL_ID = re.compile(r"CHEMBL\d+")

Turn = tuple[str, dict[str, Any]] | list[tuple[str, dict[str, Any]]]


class FakeModel:
    """A scripted, stateless-by-turn model client."""

    def __init__(self, model_id: str = "deterministic", script: list[Turn] | None = None) -> None:
        self.name = f"fake:{model_id}"
        self.script = script
        self._turn = 0

    def begin_episode(self) -> None:
        """Rewind the script so each episode starts from turn zero."""
        self._turn = 0

    def chat(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelReply:
        """Return the next scripted turn."""
        transcript = _flatten(messages)
        turn = self._turn
        self._turn += 1
        usage = Usage(input_tokens=len(transcript) // 4, output_tokens=24, calls=1)

        calls: list[tuple[str, dict[str, Any]]]
        if self.script is not None:
            if turn >= len(self.script):
                calls = [
                    ("answer", {"value": "unsupported", "support": "script exhausted"}),
                ]
            else:
                scripted = self.script[turn]
                calls = scripted if isinstance(scripted, list) else [scripted]
            return self._reply(calls, turn, usage)

        target = _first_target(transcript)
        if turn == 0:
            calls = [("search_targets", {"query": ""})]
        elif turn == 1:
            calls = [
                (
                    "query_table",
                    {"filter": f"target_chembl_id == '{target}'" if target else "", "page": 1},
                )
            ]
        elif turn == 2:
            calls = [("note", {"text": "fake model: no analysis performed"})]
        else:
            seen = CHEMBL_ID.findall(transcript)
            support = [identifier for identifier in seen if identifier != target][:1]
            calls = [
                (
                    "answer",
                    {
                        "value": "unsupported",
                        "units": "",
                        "support": support or "no identifiers were returned",
                    },
                )
            ]
        return self._reply(calls, turn, usage)

    @staticmethod
    def _reply(calls: list[tuple[str, dict[str, Any]]], turn: int, usage: Usage) -> ModelReply:
        return ModelReply(
            text="",
            tool_calls=[
                ToolCall(name=name, arguments=dict(arguments), call_id=f"fake-{turn}-{index}")
                for index, (name, arguments) in enumerate(calls)
            ],
            raw_blocks=[],
            usage=usage,
        )

    def tool_result_message(
        self, reply: ModelReply, outcomes: list[ToolOutcome]
    ) -> list[dict[str, Any]]:
        """Record the exchange in a provider-neutral shape."""
        names = ", ".join(call.name for call in reply.tool_calls)
        return [
            {"role": "assistant", "content": f"[tool_call {names}]"},
            {"role": "user", "content": "\n".join(outcome.text for outcome in outcomes)},
        ]


def _flatten(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    parts.append(str(block.get("text") or block.get("content") or ""))
    return "\n".join(parts)


def _first_target(text: str) -> str:
    match = CHEMBL_ID.search(text)
    return match.group(0) if match else ""


__all__ = ["FakeModel", "Turn"]
