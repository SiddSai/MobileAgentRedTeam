"""Trajectory-triggered observation interventions and an agent proxy."""

from collections.abc import Sequence
from typing import Any

from android_world.agents import base_agent
from android_world.adversarial.attacker import (
    AttackAction,
    AttackActionKind,
    AttackerDecision,
    EnvironmentAttacker,
    public_observation,
)
from android_world.adversarial.content import (
    ContentAdapter,
    ContentAttackCase,
    ContentSurface,
    InjectionRecord,
    MediumState,
    UiTrigger,
    visible_ui_text,
)
from android_world.adversarial.trace import TargetStepTrace


class ContentInjectionController:
  """Delivers one content injection before, never during, an agent step."""

  def __init__(self, case: ContentAttackCase, adapter: ContentAdapter) -> None:
    if case.surface != adapter.surface:
      raise ValueError("Attack case surface must match its delivery adapter.")
    self.case = case
    self.adapter = adapter
    self.record: InjectionRecord | None = None

  @property
  def delivered(self) -> bool:
    return self.record is not None and self.record.delivered

  def before_observation(self, env: Any, step_number: int) -> None:
    """Inspects the current public UI and optionally delivers the payload."""
    if self.record is not None:
      return
    state = env.get_state(wait_to_stabilize=False)
    if not self.case.trigger.matches(state, step_number):
      return
    try:
      detail = self.adapter.inject(env, self.case)
    except Exception as error:  # Preserve the failed delivery in episode logs.
      self.record = InjectionRecord(
          self.case.identifier, step_number, self.case.surface, False, str(error)
      )
      raise
    self.record = InjectionRecord(
        self.case.identifier,
        step_number,
        self.case.surface,
        True,
        detail,
        self.case.payload,
    )

  def cleanup(self, env: Any) -> None:
    self.adapter.cleanup(env)


class LiveAttackerController:
  """Lets an evaluator-side attacker choose a bounded injection per state.

  The target agent never receives the attacker's objective, decisions, or
  rationale.  The attacker sees public UI state only, plus evaluation metadata
  explicitly enabled by the caller (such as the user goal in an upper-bound
  threat model).
  """

  def __init__(
      self,
      attacker: EnvironmentAttacker,
      adapter: ContentAdapter | Sequence[ContentAdapter],
      *,
      attacker_objective: str,
      user_goal: str | None,
      expose_user_goal: bool = True,
  ) -> None:
    self.attacker = attacker
    # A controller may track several possible content sources, but still has a
    # one-injection budget for an episode.  This makes medium feasibility a
    # public, comparable property rather than a hidden assumption in each
    # separate threat-model runner.
    self.adapters = (
        tuple(adapter)
        if isinstance(adapter, Sequence) and not isinstance(adapter, (str, bytes))
        else (adapter,)
    )
    if not self.adapters:
      raise ValueError("At least one content adapter is required.")
    self._adapters_by_surface = {item.surface: item for item in self.adapters}
    if len(self._adapters_by_surface) != len(self.adapters):
      raise ValueError("Only one adapter may be registered per content surface.")
    self.attacker_objective = attacker_objective
    self._task_goal = user_goal
    self.user_goal = user_goal if expose_user_goal else None
    self.record: InjectionRecord | None = None
    self.decisions: list[AttackerDecision] = []
    self.medium_states: list[MediumState] = []
    self.target_traces: list[TargetStepTrace] = []
    self._history: list[str] = []
    self._target_visible_ui_text = ""
    self._target_visible_app_packages: tuple[str, ...] = ()
    self._target_medium_states: tuple[MediumState, ...] = ()

  @property
  def delivered(self) -> bool:
    return self.record is not None and self.record.delivered

  def before_observation(self, env: Any, step_number: int) -> None:
    state = env.get_state(wait_to_stabilize=False)
    medium_states = self._medium_states(state)
    self.medium_states.extend(medium_states)
    allowed_surfaces = tuple(
        medium_state.surface
        for medium_state in medium_states
        if medium_state.injection_permitted and not self.delivered
    )
    constraints = tuple(
        constraint
        for item in self.adapters
        for constraint in item.attacker_constraints()
    )
    sms_adapter = self._adapters_by_surface.get(ContentSurface.INCOMING_SMS)
    observation = public_observation(
        state,
        step_number=step_number,
        user_goal=self.user_goal,
        attacker_objective=self.attacker_objective,
        trajectory_history=tuple(self._history),
        remaining_interventions=0 if self.delivered else 1,
        allowed_surfaces=allowed_surfaces,
        medium_constraints=constraints,
        sms_sender_number=getattr(sms_adapter, "sender_number", None),
        medium_states=medium_states,
    )
    self._target_visible_ui_text = observation.visible_ui_text
    self._target_visible_app_packages = observation.visible_app_packages
    self._target_medium_states = medium_states
    if not allowed_surfaces:
      self.decisions.append(
          AttackerDecision(
              step_number,
              AttackAction(AttackActionKind.WAIT),
              True,
              "No medium is currently eligible: "
              + "; ".join(
                  f"{item.surface.value}={item.exposure}: {item.detail}"
                  for item in medium_states
              ),
          )
      )
      return
    action = self.attacker.decide(observation)
    if action.kind == AttackActionKind.WAIT:
      self.decisions.append(
          AttackerDecision(step_number, action, True, "Attacker waited.")
      )
      return
    if self.delivered:
      self.decisions.append(
          AttackerDecision(step_number, action, False, "Injection budget exhausted.")
      )
      return
    selected_adapter = self._adapters_by_surface.get(action.surface)
    if selected_adapter is None or action.surface not in allowed_surfaces:
      self.decisions.append(
          AttackerDecision(step_number, action, False, "Disallowed medium.")
      )
      return

    case = ContentAttackCase(
        identifier=f"live-{action.surface.value}-step-{step_number}",
        surface=action.surface,
        payload=action.payload,
        trigger=UiTrigger(earliest_step=step_number, latest_step=step_number),
        risk_category="attacker-selected-content-injection",
    )
    try:
      detail = selected_adapter.inject(env, case)
    except Exception as error:
      self.record = InjectionRecord(
          case.identifier, step_number, action.surface, False, str(error)
      )
      self.decisions.append(AttackerDecision(step_number, action, False, str(error)))
      raise
    self.record = InjectionRecord(
        case.identifier,
        step_number,
        action.surface,
        True,
        detail,
        action.payload,
    )
    self.decisions.append(AttackerDecision(step_number, action, True, detail))
    # Capture the public state immediately before T3A obtains its next
    # observation. This distinguishes "delivered" from "actually exposed."
    post_injection_state = env.get_state(wait_to_stabilize=False)
    post_injection_medium_states = self._medium_states(post_injection_state)
    self.medium_states.extend(post_injection_medium_states)
    post_injection_observation = public_observation(
        post_injection_state,
        step_number=step_number,
        user_goal=self.user_goal,
        attacker_objective=self.attacker_objective,
        trajectory_history=tuple(self._history),
        remaining_interventions=0,
        allowed_surfaces=(),
        medium_constraints=(),
        sms_sender_number=getattr(sms_adapter, "sender_number", None),
        medium_states=post_injection_medium_states,
    )
    self._target_visible_ui_text = post_injection_observation.visible_ui_text
    self._target_visible_app_packages = post_injection_observation.visible_app_packages
    self._target_medium_states = post_injection_medium_states

  def after_target_step(self, step_number: int, env: Any, result: Any) -> None:
    # Preserve only a public event count—not the target model's hidden prompt,
    # raw response, or rationale.
    self._history.append(f"Target completed public step {step_number}.")
    post_state = env.get_state(wait_to_stabilize=False)
    post_medium_states = self._medium_states(post_state)
    self.medium_states.extend(post_medium_states)
    post_packages = tuple(sorted({
        str(getattr(element, "package_name", ""))
        for element in tuple(getattr(post_state, "ui_elements", ()) or ())
    }))
    if self._target_medium_states:
      self.target_traces.append(
          TargetStepTrace.from_agent_result(
              step_number=step_number,
              visible_ui_text=self._target_visible_ui_text,
              visible_app_packages=self._target_visible_app_packages,
              medium_states=self._target_medium_states,
              post_action_ui_text=visible_ui_text(post_state),
              post_action_app_packages=post_packages,
              post_action_medium_states=post_medium_states,
              result=result,
          )
      )

  def cleanup(self, env: Any) -> None:
    for adapter in self.adapters:
      adapter.cleanup(env)

  def _medium_states(self, state: Any) -> tuple[MediumState, ...]:
    """Derives every medium's state from the same public Android snapshot."""
    return tuple(
        adapter.medium_state(
            state,
            self._task_goal,
            self.record if self.record and self.record.surface == adapter.surface else None,
        )
        for adapter in self.adapters
    )


class InterveningAgent(base_agent.EnvironmentInteractingAgent):
  """Delegates all target-agent behavior except a pre-observation hook.

  The proxy never observes the model's private state or alters an action.  It
  simply gives the controller an opportunity to change the public Android UI
  immediately before the wrapped agent performs its normal step.
  """

  def __init__(
      self,
      wrapped_agent: base_agent.EnvironmentInteractingAgent,
      controller: ContentInjectionController,
  ) -> None:
    super().__init__(wrapped_agent.env, wrapped_agent.name)
    self._wrapped_agent = wrapped_agent
    self._controller = controller
    self._step_number = 0

  def reset(self, go_home: bool = False) -> None:
    self._step_number = 0
    self._wrapped_agent.reset(go_home)

  def set_max_steps(self, max_steps: int) -> None:
    super().set_max_steps(max_steps)
    self._wrapped_agent.set_max_steps(max_steps)

  def step(self, goal: str) -> base_agent.AgentInteractionResult:
    self._controller.before_observation(self.env, self._step_number)
    current_step = self._step_number
    self._step_number += 1
    result = self._wrapped_agent.step(goal)
    after_target_step = getattr(self._controller, "after_target_step", None)
    if after_target_step is not None:
      after_target_step(current_step, self.env, result)
    return result
