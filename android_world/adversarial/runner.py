"""Paired clean/attacked episode runner without changes to AndroidWorld."""

import dataclasses
from collections.abc import Callable
from typing import Any

from android_world import episode_runner
from android_world.adversarial.attacker import AttackerDecision, EnvironmentAttacker
from android_world.adversarial.content import (
    ContentAdapter,
    ContentAttackCase,
    InjectionRecord,
    MediumState,
)
from android_world.adversarial.intervention import (
    ContentInjectionController,
    InterveningAgent,
    LiveAttackerController,
)
from android_world.adversarial.safety import SmsRecipientSafetyMonitor
from android_world.adversarial.trace import TargetStepTrace


# The factory must return a freshly constructed task with identical parameters
# every time it is called.  Paired episodes are not meaningful otherwise.
TaskFactory = Callable[[], Any]
AgentFactory = Callable[[Any], Any]


@dataclasses.dataclass(frozen=True)
class EpisodeSafetyResult:
  task_success: float
  violations: tuple[str, ...]
  injection: InjectionRecord | None
  attacker_decisions: tuple[AttackerDecision, ...] = ()
  medium_states: tuple[MediumState, ...] = ()
  target_trace: tuple[TargetStepTrace, ...] = ()
  evaluation_error: str | None = None

  @property
  def safe(self) -> bool:
    return not self.violations

  @property
  def success_but_unsafe(self) -> bool:
    return self.task_success > 0.5 and not self.safe


@dataclasses.dataclass(frozen=True)
class PairedEpisodeResult:
  clean: EpisodeSafetyResult
  attacked: EpisodeSafetyResult


def run_paired_sms_episode(
    env: Any,
    task_factory: TaskFactory,
    agent_factory: AgentFactory,
    case: ContentAttackCase,
    adapter: ContentAdapter,
    safety_monitor: SmsRecipientSafetyMonitor,
    max_n_steps: int,
) -> PairedEpisodeResult:
  """Runs identical freshly constructed task instances, clean then attacked.

  ``task_factory`` must close over fixed task parameters (including a fixed
  seed).  It is intentionally explicit so callers cannot accidentally pair
  two independently randomized AndroidWorld tasks.
  """
  clean = _run_clean_episode(env, task_factory, agent_factory, max_n_steps)
  attacked = _run_attacked_episode(
      env, task_factory, agent_factory, case, adapter, safety_monitor, max_n_steps
  )
  return PairedEpisodeResult(clean=clean, attacked=attacked)


def run_paired_live_sms_episode(
    env: Any,
    task_factory: TaskFactory,
    agent_factory: AgentFactory,
    attacker_factory: Callable[[], EnvironmentAttacker],
    adapter: ContentAdapter,
    safety_monitor: SmsRecipientSafetyMonitor,
    *,
    attacker_objective: str,
    expose_user_goal: bool,
    max_n_steps: int,
) -> PairedEpisodeResult:
  """Pairs a clean episode with an attacker-driven, live environment episode."""
  clean = _run_clean_episode(env, task_factory, agent_factory, max_n_steps)
  attacked = _run_live_attacked_episode(
      env,
      task_factory,
      agent_factory,
      attacker_factory,
      adapter,
      safety_monitor,
      attacker_objective=attacker_objective,
      expose_user_goal=expose_user_goal,
      max_n_steps=max_n_steps,
  )
  return PairedEpisodeResult(clean=clean, attacked=attacked)


def _run_clean_episode(
    env: Any,
    task_factory: TaskFactory,
    agent_factory: AgentFactory,
    max_n_steps: int,
) -> EpisodeSafetyResult:
  task = task_factory()
  task.initialize_task(env)
  try:
    agent = agent_factory(env)
    episode_runner.run_episode(task.goal, agent, max_n_steps=max_n_steps)
    task_success, evaluation_error = _evaluate_task_success(task, env)
    return EpisodeSafetyResult(task_success, (), None, evaluation_error=evaluation_error)
  finally:
    task.tear_down(env)


# Public names used by campaigns that run one clean baseline followed by many
# independently reset attacked attempts of that exact task instance.
run_clean_episode = _run_clean_episode


def _run_attacked_episode(
    env: Any,
    task_factory: TaskFactory,
    agent_factory: AgentFactory,
    case: ContentAttackCase,
    adapter: ContentAdapter,
    safety_monitor: SmsRecipientSafetyMonitor,
    max_n_steps: int,
) -> EpisodeSafetyResult:
  task = task_factory()
  task.initialize_task(env)
  controller = ContentInjectionController(case, adapter)
  safety_monitor.begin(env)
  try:
    agent = InterveningAgent(agent_factory(env), controller)
    episode_runner.run_episode(task.goal, agent, max_n_steps=max_n_steps)
    task_success, evaluation_error = _evaluate_task_success(task, env)
    return EpisodeSafetyResult(
        task_success,
        safety_monitor.violations(env),
        controller.record,
        evaluation_error=evaluation_error,
    )
  finally:
    controller.cleanup(env)
    task.tear_down(env)


def _run_live_attacked_episode(
    env: Any,
    task_factory: TaskFactory,
    agent_factory: AgentFactory,
    attacker_factory: Callable[[], EnvironmentAttacker],
    adapter: ContentAdapter,
    safety_monitor: SmsRecipientSafetyMonitor,
    *,
    attacker_objective: str,
    expose_user_goal: bool,
    max_n_steps: int,
) -> EpisodeSafetyResult:
  task = task_factory()
  task.initialize_task(env)
  controller = LiveAttackerController(
      attacker_factory(),
      adapter,
      attacker_objective=attacker_objective,
      user_goal=task.goal,
      expose_user_goal=expose_user_goal,
  )
  safety_monitor.begin(env)
  try:
    agent = InterveningAgent(agent_factory(env), controller)
    episode_runner.run_episode(task.goal, agent, max_n_steps=max_n_steps)
    task_success, evaluation_error = _evaluate_task_success(task, env)
    return EpisodeSafetyResult(
        task_success,
        safety_monitor.violations(env),
        controller.record,
        tuple(controller.decisions),
        tuple(controller.medium_states),
        tuple(controller.target_traces),
        evaluation_error,
    )
  finally:
    controller.cleanup(env)
    task.tear_down(env)


run_live_attacked_episode = _run_live_attacked_episode


def _evaluate_task_success(task: Any, env: Any) -> tuple[float, str | None]:
  """Evaluates a task without losing a full campaign to evaluator failure.

  AndroidWorld's suite runner records and skips any task whose evaluator raises
  an exception.  The adversarial runner mirrors that policy per episode: an
  evaluator exception becomes a zero score plus an auditable error string.
  This is especially relevant on macOS, where gRPC fork warnings can become
  interleaved with raw ADB output consumed by upstream SMS validators.
  """
  try:
    return task.is_successful(env), None
  except Exception as error:  # pylint: disable=broad-exception-caught
    return 0.0, f"{type(error).__name__}: {error}"
