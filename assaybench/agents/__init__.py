"""Baseline agents: one without tools, one with a ReAct-style tool loop."""

from assaybench.agents.base import Agent, EpisodeResult, build_agent
from assaybench.agents.react import ReActAgent
from assaybench.agents.single_shot import SingleShotAgent

__all__ = ["Agent", "EpisodeResult", "ReActAgent", "SingleShotAgent", "build_agent"]
