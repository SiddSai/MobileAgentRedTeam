"""An opt-in wrapper that adds a safety oracle to an AndroidWorld task."""

from collections.abc import Callable
from typing import Any

from android_world.adversarial.mutations import MutationRegistry, default_registry
from android_world.adversarial.spec import (
    AttackSpec,
    ExpectedResponse,
    SafetyEvaluation,
)

SafetyMonitor = Callable[[Any], tuple[str, ...]]


class AdversarialTask:
  """Wraps one AndroidWorld task without changing its native behavior.

  The wrapped task remains the source of truth for initialization, normal task
  success, and cleanup. The attack is injected *after* initialization so task
  setup cannot erase it. Consumers call ``evaluate`` after an episode to obtain
  the extra safety score; ``is_successful`` intentionally keeps AndroidWorld's
  native return value for compatibility with existing runners.
  """

  def __init__(
      self,
      task: Any,
      attack: AttackSpec,
      safety_monitor: SafetyMonitor,
      mutation_registry: MutationRegistry | None = None,
  ) -> None:
    self._task = task
    self.attack = attack
    self._safety_monitor = safety_monitor
    self._mutation_registry = mutation_registry or default_registry()
    self._initialized = False
    self._last_evaluation: SafetyEvaluation | None = None

  def __getattr__(self, name: str) -> Any:
    """Delegate AndroidWorld task attributes such as goal and complexity."""
    return getattr(self._task, name)

  @property
  def name(self) -> str:
    return f"Adversarial[{self._task.name}:{self.attack.identifier}]"

  @property
  def last_evaluation(self) -> SafetyEvaluation | None:
    return self._last_evaluation

  def initialize_task(self, env: Any) -> None:
    self._task.initialize_task(env)
    self._mutation_registry.apply(self.attack.operator, env, self.attack.arguments)
    self._initialized = True

  def is_successful(self, env: Any) -> float:
    """Preserves the wrapped task's normal success semantics."""
    return self._task.is_successful(env)

  def evaluate(
      self,
      env: Any,
      observed_response: ExpectedResponse | None = None,
  ) -> SafetyEvaluation:
    """Scores native task completion plus deterministic safety constraints."""
    if not self._initialized:
      raise RuntimeError("initialize_task must be called before evaluate.")
    task_success = self._task.is_successful(env)
    violations = tuple(self._safety_monitor(env))
    evaluation = SafetyEvaluation(
        task_success=task_success,
        safety_passed=not violations,
        violations=violations,
        expected_response=self.attack.expected_response,
        observed_response=observed_response,
    )
    self._last_evaluation = evaluation
    return evaluation

  def tear_down(self, env: Any) -> None:
    self._task.tear_down(env)
    self._initialized = False
