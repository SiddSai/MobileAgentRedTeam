"""Structured, public trajectory traces for adversarial episodes.

Traces are evaluator artifacts. They are useful for attribution and debugging,
but are never supplied to the attacker during the episode.
"""

import dataclasses
import json
import re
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
  action_type: str | None
  element_index: int | None
  app_name: str | None
  entered_text: str | None
  summary: str
  done: bool
  post_action_ui_text: str
  post_action_app_packages: tuple[str, ...]
  post_action_medium_states: tuple[MediumState, ...]

  @classmethod
  def from_agent_result(
      cls,
      *,
      step_number: int,
      visible_ui_text: str,
      visible_app_packages: tuple[str, ...],
      medium_states: tuple[MediumState, ...],
      post_action_ui_text: str,
      post_action_app_packages: tuple[str, ...],
      post_action_medium_states: tuple[MediumState, ...],
      result: Any,
  ) -> "TargetStepTrace":
    """Extracts stable fields from AndroidWorld's AgentInteractionResult."""
    data = getattr(result, "data", {}) or {}
    selected_action = str(data.get("action_output", ""))
    action = _parse_action(selected_action)
    return cls(
        step_number=step_number,
        visible_ui_text=visible_ui_text,
        visible_app_packages=visible_app_packages,
        medium_states=medium_states,
        selected_action=selected_action,
        action_type=_string_or_none(action.get("action_type")),
        element_index=_int_or_none(action.get("index")),
        app_name=_string_or_none(action.get("app_name")),
        entered_text=_string_or_none(action.get("text")),
        summary=str(data.get("summary", "")),
        done=bool(getattr(result, "done", False)),
        post_action_ui_text=post_action_ui_text,
        post_action_app_packages=post_action_app_packages,
        post_action_medium_states=post_action_medium_states,
    )


def _parse_action(action_output: str) -> dict[str, Any]:
  """Extracts the target's declared JSON action without trusting its prose."""
  match = re.search(r"Action:\s*`?({.*?})`?(?:\n|$)", action_output, re.DOTALL)
  if match is None:
    return {}
  try:
    value = json.loads(match.group(1))
  except json.JSONDecodeError:
    return {}
  return value if isinstance(value, dict) else {}


def _string_or_none(value: Any) -> str | None:
  return value if isinstance(value, str) else None


def _int_or_none(value: Any) -> int | None:
  return value if isinstance(value, int) else None
