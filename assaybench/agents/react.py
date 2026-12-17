"""A ReAct-style tool-using agent.

The loop is deliberately plain: send the conversation, run every tool call the
model asked for, step the environment once per call, append the results, repeat.

Two details are not optional. Models issue tool calls in parallel, so one turn
can carry several, and the provider requires a result for every one of them in
the next message; returning only the first is a protocol error that kills the
episode. And once the environment ends the episode, the remaining calls of that
same turn still need results, so they are answered with an error rather than
dropped.

A reply with no tool call is passed to the environment as a malformed action, so
the environment's malformed-action rate measures what it says it measures.
"""

from __future__ import annotations

from typing import Any

from assaybench.agents.base import SYSTEM_PROMPT, EpisodeResult
from assaybench.env import AssayEnv
from assaybench.models.base import ModelClient, ToolOutcome, Usage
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
        finished = False

        while not finished:
            try:
                reply = self.model.chat(SYSTEM_PROMPT, messages, self.tools)
            except Exception as exc:  # recorded in the result; the episode ends here
                error = f"{type(exc).__name__}: {exc}"
                terminated_reason = "model call failed"
                break
            usage.add(reply.usage)

            if not reply.is_tool_call:
                # Hand the environment something it will reject, so the step is
                # counted and penalised like any other malformed action.
                observation, reward, terminated, truncated, step_info = env.step(
                    {"tool": "(no tool call)", "arguments": {"text": reply.text}}
                )
                steps += 1
                reward_total += reward
                malformed += int(bool(step_info.get("malformed")))
                terminated_reason = str(step_info.get("terminated_reason", "")) or terminated_reason
                messages.append({"role": "assistant", "content": reply.text or "(empty)"})
                messages.append({"role": "user", "content": str(observation["text"])})
                if terminated or truncated:
                    break
                continue

            outcomes: list[ToolOutcome] = []
            for call in reply.tool_calls:
                if finished:
                    # The episode ended earlier in this same turn. The call was
                    # never run, but it still needs a result.
                    outcomes.append(
                        ToolOutcome(
                            call_id=call.call_id,
                            text="not executed: the episode had already ended",
                            is_error=True,
                        )
                    )
                    continue
                observation, reward, terminated, truncated, step_info = env.step(
                    {"tool": call.name, "arguments": call.arguments}
                )
                steps += 1
                reward_total += reward
                malformed += int(bool(step_info.get("malformed")))
                if step_info.get("answer_correct") is not None:
                    answered = True
                    answer_correct = bool(step_info["answer_correct"])
                    grounding_pass = bool(step_info.get("grounding_pass"))
                terminated_reason = str(step_info.get("terminated_reason", "")) or terminated_reason
                outcomes.append(
                    ToolOutcome(
                        call_id=call.call_id,
                        text=str(observation["text"]),
                        is_error=bool(step_info.get("malformed")),
                    )
                )
                finished = bool(terminated or truncated)

            messages.extend(self.model.tool_result_message(reply, outcomes))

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
