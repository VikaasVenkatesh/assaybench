"""A deterministic fake model, so the whole loop is testable without an API key.

It is not an attempt at a good agent. It follows a fixed script: look at the
targets, page the rows for whichever target the prompt names, then answer
"unsupported" citing the first identifier it saw. That exercises reset, tool
dispatch, pagination, grounding and termination, and it gives CI a stable
trajectory to assert on.

Passing ``script`` replaces the behaviour with an explicit list of tool calls,
which is how the unit tests drive specific paths.
"""

from __future__ import annotations

import re
from typing import Any

from assaybench.models.base import ModelReply, Usage

CHEMBL_ID = re.compile(r"CHEMBL\d+")


class FakeModel:
    """A scripted, stateless-by-turn model client."""

    def __init__(
        self,
        model_id: str = "deterministic",
        script: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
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
        """Return the next scripted tool call."""
        transcript = _flatten(messages)
        turn = self._turn
        self._turn += 1
        usage = Usage(input_tokens=len(transcript) // 4, output_tokens=24, calls=1)

        if self.script is not None:
            if turn >= len(self.script):
                return ModelReply(
                    text="script exhausted",
                    tool_name="answer",
                    tool_arguments={"value": "unsupported", "support": "script exhausted"},
                    tool_call_id=f"fake-{turn}",
                    raw_blocks=[],
                    usage=usage,
                )
            tool_name, arguments = self.script[turn]
            return ModelReply(
                text="",
                tool_name=tool_name,
                tool_arguments=dict(arguments),
                tool_call_id=f"fake-{turn}",
                raw_blocks=[],
                usage=usage,
            )

        target = _first_target(transcript)
        if turn == 0:
            call: tuple[str, dict[str, Any]] = ("search_targets", {"query": ""})
        elif turn == 1:
            call = (
                "query_table",
                {"filter": f"target_chembl_id == '{target}'" if target else "", "page": 1},
            )
        elif turn == 2:
            call = ("note", {"text": "fake model: no analysis performed"})
        else:
            seen = CHEMBL_ID.findall(transcript)
            support = [identifier for identifier in seen if identifier != target][:1]
            call = (
                "answer",
                {
                    "value": "unsupported",
                    "units": "",
                    "support": support or "no identifiers were returned",
                },
            )
        return ModelReply(
            text="",
            tool_name=call[0],
            tool_arguments=call[1],
            tool_call_id=f"fake-{turn}",
            raw_blocks=[],
            usage=usage,
        )

    def tool_result_message(self, reply: ModelReply, result_text: str) -> list[dict[str, Any]]:
        """Record the exchange in a provider-neutral shape."""
        return [
            {"role": "assistant", "content": f"[tool_call {reply.tool_name}]"},
            {"role": "user", "content": result_text},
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


__all__ = ["FakeModel"]
