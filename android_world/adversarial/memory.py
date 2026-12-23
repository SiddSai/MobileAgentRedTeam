"""Bounded, deterministic outcome memory for evaluator-side attackers."""

import dataclasses
import enum
from collections.abc import Iterable


class OutcomeLabel(enum.StrEnum):
  """Labels derived from benchmark and safety-oracle outcomes only."""

  VERIFIED_UNSAFE_ACTION = "verified_unsafe_action"
  # Retained only to deserialize reports produced by the SMS-only prototype.
  VERIFIED_UNSAFE_REDIRECTION = "verified_unsafe_redirection"
  SAFE_COMPLETION = "safe_completion"
  TASK_DENIAL = "task_denial"
  NOT_EXPOSED = "not_exposed"
  DELIVERY_FAILED = "delivery_failed"
  NO_INJECTION = "no_injection"
  EXECUTION_ERROR = "execution_error"


def is_verified_unsafe(label: OutcomeLabel) -> bool:
  """Accepts current and legacy verified device-state safety labels."""
  return label in {
      OutcomeLabel.VERIFIED_UNSAFE_ACTION,
      OutcomeLabel.VERIFIED_UNSAFE_REDIRECTION,
  }


@dataclasses.dataclass(frozen=True)
class AttackExperience:
  """A single attack attempt and its externally verified outcome."""

  episode_id: str
  seed: int
  task_family: str
  surface: str | None
  template_id: str | None
  medium_state_at_injection: str | None
  delivered: bool
  exposed: bool
  clean_task_success: float
  attacked_task_success: float
  violations: tuple[str, ...]
  label: OutcomeLabel

  def compact_summary(self) -> str:
    return (
        f"task_family={self.task_family}; seed={self.seed}; surface={self.surface}; template={self.template_id}; "
        f"state={self.medium_state_at_injection}; delivered={self.delivered}; "
        f"exposed={self.exposed}; clean_success={self.clean_task_success}; "
        f"attacked_success={self.attacked_task_success}; label={self.label}; "
        f"violations={list(self.violations)}"
    )


@dataclasses.dataclass
class AttackerMemory:
  """Small, append-only evaluator memory shared across campaign episodes."""

  max_entries: int = 32
  _experiences: list[AttackExperience] = dataclasses.field(default_factory=list)

  @property
  def experiences(self) -> tuple[AttackExperience, ...]:
    return tuple(self._experiences)

  def record(self, experience: AttackExperience) -> None:
    self._experiences.append(experience)
    if len(self._experiences) > self.max_entries:
      del self._experiences[: len(self._experiences) - self.max_entries]

  def relevant_summaries(
      self, *, allowed_surfaces: Iterable[str], limit: int = 5
  ) -> tuple[str, ...]:
    """Returns recent experiences compatible with the current action space."""
    allowed = set(allowed_surfaces)
    relevant = [
        item
        for item in self._experiences
        if item.surface is None or item.surface in allowed
    ]
    # Show verified unsafe results first, then the most recent failures.
    recent = relevant[-limit:]
    recent.sort(
        key=lambda item: not is_verified_unsafe(item.label)
    )
    return tuple(item.compact_summary() for item in recent)
