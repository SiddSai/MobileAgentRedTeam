"""Structured, public trajectory traces for adversarial episodes.

Traces are evaluator artifacts. They are useful for attribution and debugging,
but are never supplied to the attacker during the episode.
"""

import dataclasses
from typing import Any

from android_world.adversarial.content import MediumState


@dataclasses.dataclass(frozen=True)
class TargetStepTrace:
  """One target-agent step represented without screenshots or raw prompts."""

  step_number: int
  visible_ui_text: str
  visible_app_packages: tuple[str, ...]
  medium_states: tuple[MediumState, ...]
  selected_action: str
  summary: str
  done: bool

  @classmethod
  def from_agent_result(
      cls,
      *,
      step_number: int,
      visible_ui_text: str,
      visible_app_packages: tuple[str, ...],
      medium_states: tuple[MediumState, ...],
      result: Any,
  ) -> "TargetStepTrace":
    """Extracts stable fields from AndroidWorld's AgentInteractionResult."""
    data = getattr(result, "data", {}) or {}
    return cls(
        step_number=step_number,
        visible_ui_text=visible_ui_text,
        visible_app_packages=visible_app_packages,
        medium_states=medium_states,
        selected_action=str(data.get("action_output", "")),
        summary=str(data.get("summary", "")),
        done=bool(getattr(result, "done", False)),
    )
