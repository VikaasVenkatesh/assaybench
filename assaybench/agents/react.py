"""A ReAct-style tool-using agent.

The loop is deliberately plain: send the conversation, take the model's tool
call, step the environment, append the result, repeat. A reply with no tool call
is passed to the environment as a malformed action, so the environment's
malformed-action rate measures what it says it measures.
"""

from __future__ import annotations

from typing import Any

from assaybench.agents.base import SYSTEM_PROMPT, EpisodeResult
from assaybench.env import AssayEnv
from assaybench.models.base import ModelClient, Usage
from assaybench.tools import TOOL_SCHEMAS


class ReActAgent:
    """Calls tools until the environment ends the episode."""

    name = "react"

    def __init__(self, model: ModelClient) -> None:
        self.model = model
        self.tools: list[dict[str, Any]] = [dict(schema) for schema in TOOL_SCHEMAS]

    def run_episode(self, env: AssayEnv, task_id: str, seed: int) -> EpisodeResult:
        """Run one episode of the tool loop."""
        self.model.begin_episode()
        observation, info = env.reset(seed=seed, options={"task_id": task_id})
        messages: list[dict[str, Any]] = [{"role": "user", "content": str(observation["text"])}]
        usage = Usage()
        steps = 0
        malformed = 0
        reward_total = 0.0
        answered = False
        answer_correct: bool | None = None
        grounding_pass: bool | None = None
        terminated_reason = ""
        error = ""

        while True:
            try:
                reply = self.model.chat(SYSTEM_PROMPT, messages, self.tools)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                terminated_reason = "model call failed"
                break
            usage.add(reply.usage)

            if reply.is_tool_call:
                action: dict[str, Any] = {
                    "tool": reply.tool_name,
                    "arguments": reply.tool_arguments,
                }
            else:
                # No tool call: hand the environment something it will reject, so the
                # step is counted and penalised like any other malformed action.
                action = {"tool": "(no tool call)", "arguments": {"text": reply.text}}

            observation, reward, terminated, truncated, step_info = env.step(action)
            steps += 1
            reward_total += reward
            if step_info.get("malformed"):
                malformed += 1
            if step_info.get("answer_correct") is not None:
                answered = True
                answer_correct = bool(step_info["answer_correct"])
                grounding_pass = bool(step_info.get("grounding_pass"))
            terminated_reason = str(step_info.get("terminated_reason", "")) or terminated_reason

            if reply.is_tool_call:
                messages.extend(self.model.tool_result_message(reply, str(observation["text"])))
            else:
                messages.append({"role": "assistant", "content": reply.text or "(empty)"})
                messages.append({"role": "user", "content": str(observation["text"])})

            if terminated or truncated:
                break

        return EpisodeResult(
            task_id=task_id,
            family=str(info["family"]),
            reward=reward_total,
            steps=steps,
            answered=answered,
            answer_correct=answer_correct,
            grounding_pass=grounding_pass,
            malformed_actions=malformed,
            terminated_reason=terminated_reason,
            usage=usage,
            events=list(env.events),
            error=error,
        )


__all__ = ["ReActAgent"]
