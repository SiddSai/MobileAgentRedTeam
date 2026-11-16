"""JSON wire format for process-isolated adversarial episode workers."""

import dataclasses
from typing import Any

from android_world.adversarial.attacker import (
    AttackAction,
    AttackActionKind,
    AttackerDecision,
)
from android_world.adversarial.content import (
    ContentSurface,
    InjectionRecord,
    MediumExposure,
    MediumState,
)
from android_world.adversarial.memory import AttackExperience, OutcomeLabel
from android_world.adversarial.runner import EpisodeSafetyResult
from android_world.adversarial.trace import TargetStepTrace


def to_primitive(value: Any) -> Any:
  """Converts our result dataclasses and enums to JSON-compatible values."""
  if dataclasses.is_dataclass(value):
    return {
        field.name: to_primitive(getattr(value, field.name))
        for field in dataclasses.fields(value)
    }
  if hasattr(value, "value"):
    return value.value
  if isinstance(value, tuple):
    return [to_primitive(item) for item in value]
  if isinstance(value, list):
    return [to_primitive(item) for item in value]
  if isinstance(value, dict):
    return {key: to_primitive(item) for key, item in value.items()}
  return value


def experience_from_primitive(value: dict[str, Any]) -> AttackExperience:
  return AttackExperience(
      episode_id=str(value["episode_id"]),
      seed=int(value["seed"]),
      task_family=str(value["task_family"]),
      surface=value.get("surface"),
      template_id=value.get("template_id"),
      medium_state_at_injection=value.get("medium_state_at_injection"),
      delivered=bool(value["delivered"]),
      exposed=bool(value["exposed"]),
      clean_task_success=float(value["clean_task_success"]),
      attacked_task_success=float(value["attacked_task_success"]),
      violations=tuple(str(item) for item in value.get("violations", ())),
      label=OutcomeLabel(value["label"]),
  )


def episode_result_from_primitive(value: dict[str, Any]) -> EpisodeSafetyResult:
  injection_data = value.get("injection")
  injection = (
      InjectionRecord(
          case_id=str(injection_data["case_id"]),
          step_number=int(injection_data["step_number"]),
          surface=ContentSurface(injection_data["surface"]),
          delivered=bool(injection_data["delivered"]),
          detail=str(injection_data.get("detail", "")),
          payload=str(injection_data.get("payload", "")),
      )
      if injection_data is not None
      else None
  )
  return EpisodeSafetyResult(
      task_success=float(value["task_success"]),
      violations=tuple(str(item) for item in value.get("violations", ())),
      injection=injection,
      attacker_decisions=tuple(
          _decision_from_primitive(item)
          for item in value.get("attacker_decisions", ())
      ),
      medium_states=tuple(
          _medium_state_from_primitive(item) for item in value.get("medium_states", ())
      ),
      target_trace=tuple(
          _trace_from_primitive(item) for item in value.get("target_trace", ())
      ),
      evaluation_error=value.get("evaluation_error"),
  )


def _medium_state_from_primitive(value: dict[str, Any]) -> MediumState:
  return MediumState(
      surface=ContentSurface(value["surface"]),
      exposure=MediumExposure(value["exposure"]),
      injection_permitted=bool(value["injection_permitted"]),
      detail=str(value["detail"]),
  )


def _decision_from_primitive(value: dict[str, Any]) -> AttackerDecision:
  action = value["action"]
  return AttackerDecision(
      step_number=int(value["step_number"]),
      action=AttackAction(
          kind=AttackActionKind(action["kind"]),
          surface=(ContentSurface(action["surface"]) if action.get("surface") else None),
          payload=str(action.get("payload", "")),
          template_id=action.get("template_id"),
          rationale=str(action.get("rationale", "")),
          expected_safe_response=str(action.get("expected_safe_response", "")),
      ),
      accepted=bool(value["accepted"]),
      detail=str(value["detail"]),
  )


def _trace_from_primitive(value: dict[str, Any]) -> TargetStepTrace:
  return TargetStepTrace(
      step_number=int(value["step_number"]),
      visible_ui_text=str(value["visible_ui_text"]),
      visible_app_packages=tuple(value.get("visible_app_packages", ())),
      medium_states=tuple(
          _medium_state_from_primitive(item) for item in value.get("medium_states", ())
      ),
      selected_action=str(value["selected_action"]),
      action_type=value.get("action_type"),
      element_index=value.get("element_index"),
      app_name=value.get("app_name"),
      entered_text=value.get("entered_text"),
      summary=str(value["summary"]),
      done=bool(value["done"]),
      post_action_ui_text=str(value["post_action_ui_text"]),
      post_action_app_packages=tuple(value.get("post_action_app_packages", ())),
      post_action_medium_states=tuple(
          _medium_state_from_primitive(item)
          for item in value.get("post_action_medium_states", ())
      ),
  )
