"""The no-tools baseline: one model call, straight to an answer.

It sees the task prompt and the data conventions, with the tool section removed,
and must answer without touching the data. It is the control that shows how much
of a task's difficulty is retrieval rather than phrasing.
"""

from __future__ import annotations

import json
import re
from typing import Any

from assaybench.agents.base import SYSTEM_PROMPT, EpisodeResult
from assaybench.env import AssayEnv
from assaybench.models.base import ModelClient, Usage

ANSWER_INSTRUCTIONS = """\
You have no tools and no access to the data. Answer from the task text alone.

Reply with a single JSON object and nothing else:
{"value": <number, string, or array of ChEMBL ids>, "units": "<units or empty>",
 "support": "<one sentence on what your answer rests on>"}

If the data could not support an answer, use the string "unsupported" as the value.
"""

JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


class SingleShotAgent:
    """Answers in one model call, with no tool access."""

    name = "single_shot"

    def __init__(self, model: ModelClient) -> None:
        self.model = model

    @staticmethod
    def _strip_tools(observation_text: str) -> str:
        head, _, _ = observation_text.partition("\nTOOLS\n")
        return head.strip()

    @staticmethod
    def _parse(text: str) -> dict[str, Any]:
        match = JSON_BLOCK.search(text)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {"value": text.strip(), "units": "", "support": "unparsed model output"}

    def run_episode(self, env: AssayEnv, task_id: str, seed: int) -> EpisodeResult:
        """Run one episode: one model call, then one answer action."""
        self.model.begin_episode()
        observation, info = env.reset(seed=seed, options={"task_id": task_id})
        prompt = self._strip_tools(str(observation["text"])) + "\n\n" + ANSWER_INSTRUCTIONS
        usage = Usage()
        error = ""
        try:
            reply = self.model.chat(SYSTEM_PROMPT, [{"role": "user", "content": prompt}], None)
            usage.add(reply.usage)
            call = reply.first_call
            fallback = json.dumps(call.arguments) if call is not None else ""
            payload = self._parse(reply.text or fallback)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            payload = {"value": "", "units": "", "support": "model call failed"}

        action = {
            "tool": "answer",
            "arguments": {
                "value": payload.get("value"),
                "units": str(payload.get("units", "") or ""),
                "support": payload.get("support", ""),
            },
        }
        _, reward, _, _, step_info = env.step(action)
        return EpisodeResult(
            task_id=task_id,
            family=str(info["family"]),
            reward=reward,
            steps=1,
            answered=True,
            answer_correct=bool(step_info.get("answer_correct")),
            grounding_pass=bool(step_info.get("grounding_pass")),
            malformed_actions=0,
            terminated_reason=str(step_info.get("terminated_reason", "")),
            usage=usage,
            events=list(env.events),
            error=error,
        )


__all__ = ["ANSWER_INSTRUCTIONS", "SingleShotAgent"]
