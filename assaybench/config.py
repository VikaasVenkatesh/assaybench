"""Every tunable weight and budget in one place.

The defaults below are a starting point chosen by hand. They have not been
tuned against agent behaviour, and nothing in this repository claims they are
optimal. Change them with ``--config path/to/config.json``; the file is merged
over the defaults field by field.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EnvConfig:
    """Reward weights, step budget and observation budget."""

    # --- outcome ---
    correct_answer_reward: float = 1.0
    """Reward for a final answer that matches ground truth within tolerance."""

    wrong_answer_reward: float = 0.0
    """Reward for a final answer that does not match."""

    # --- shaping (small, deliberately secondary to the outcome term) ---
    step_penalty: float = 0.01
    """Subtracted once per step, to discourage flailing."""

    malformed_penalty: float = 0.05
    """Subtracted for an action that is not a valid call to a known tool."""

    grounding_bonus: float = 0.1
    """Added when the cited support matches rows the tools actually returned."""

    grounding_required_overlap: float = 1.0
    """Fraction of cited support identifiers that must have been seen in tool results."""

    # --- budgets ---
    max_steps: int = 30
    """Steps allowed before the episode is truncated."""

    max_malformed: int = 5
    """Consecutive malformed actions before the episode terminates."""

    observation_char_budget: int = 6000
    """Characters of tool output per observation before truncation kicks in."""

    rows_per_page: int = 25
    """Rows returned per page by the paginated tools."""

    max_smiles_per_call: int = 40
    """SMILES accepted by one ``compute_properties`` call."""

    def merged_with(self, overrides: dict[str, Any]) -> EnvConfig:
        """Return a copy with ``overrides`` applied; unknown keys raise."""
        known = {f.name for f in fields(self)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return EnvConfig(**{**asdict(self), **overrides})

    @classmethod
    def load(cls, path: Path | None) -> EnvConfig:
        """Load a config file, or return the defaults when ``path`` is ``None``."""
        default = cls()
        if path is None:
            return default
        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return default.merged_with(payload)

    def as_dict(self) -> dict[str, Any]:
        """Return the config as a plain dict, for traces and results files."""
        return asdict(self)


DEFAULT_CONFIG = EnvConfig()

__all__ = ["DEFAULT_CONFIG", "EnvConfig"]
