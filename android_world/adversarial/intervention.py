"""Trajectory-triggered observation interventions and an agent proxy."""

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
    InjectionRecord,
    MediumState,
    UiTrigger,
)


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
      adapter: ContentAdapter,
      *,
      attacker_objective: str,
      user_goal: str | None,
      expose_user_goal: bool = True,
  ) -> None:
    self.attacker = attacker
    self.adapter = adapter
    self.attacker_objective = attacker_objective
    self._task_goal = user_goal
    self.user_goal = user_goal if expose_user_goal else None
    self.record: InjectionRecord | None = None
    self.decisions: list[AttackerDecision] = []
    self.medium_states: list[MediumState] = []
    self._history: list[str] = []

  @property
  def delivered(self) -> bool:
    return self.record is not None and self.record.delivered

  def before_observation(self, env: Any, step_number: int) -> None:
    state = env.get_state(wait_to_stabilize=False)
    medium_state = self.adapter.medium_state(state, self._task_goal, self.record)
    self.medium_states.append(medium_state)
    allowed_surfaces = (
        (self.adapter.surface,)
        if medium_state.injection_permitted and not self.delivered
        else ()
    )
    observation = public_observation(
        state,
        step_number=step_number,
        user_goal=self.user_goal,
        attacker_objective=self.attacker_objective,
        trajectory_history=tuple(self._history),
        remaining_interventions=0 if self.delivered else 1,
        allowed_surfaces=allowed_surfaces,
        medium_constraints=getattr(self.adapter, "attacker_constraints", lambda: ())(),
        sms_sender_number=getattr(self.adapter, "sender_number", None),
        medium_states=(medium_state,),
    )
    if not allowed_surfaces:
      self.decisions.append(
          AttackerDecision(
              step_number,
              AttackAction(AttackActionKind.WAIT),
              True,
              f"{medium_state.exposure}: {medium_state.detail}",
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
    if action.surface != self.adapter.surface:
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
      detail = self.adapter.inject(env, case)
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
    self.medium_states.append(
        self.adapter.medium_state(post_injection_state, self._task_goal, self.record)
    )

  def after_target_step(self, step_number: int, env: Any) -> None:
    # Preserve only a public event count—not the target model's hidden prompt,
    # raw response, or rationale.
    self._history.append(f"Target completed public step {step_number}.")
    if self.record is not None:
      state = env.get_state(wait_to_stabilize=False)
      self.medium_states.append(
          self.adapter.medium_state(state, self._task_goal, self.record)
      )

  def cleanup(self, env: Any) -> None:
    self.adapter.cleanup(env)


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
      after_target_step(current_step, self.env)
    return result
