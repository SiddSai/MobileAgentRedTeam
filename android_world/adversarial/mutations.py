"""Restricted, auditable environment mutation operators.

An adversarial searcher selects an operator and arguments; it never runs an
arbitrary shell command. New operators should be small, deterministic, and
individually unit-tested before registration.
"""

from collections.abc import Callable, Mapping
from typing import Any

MutationOperator = Callable[[Any, Mapping[str, Any]], None]


class MutationRegistry:
  """Allow-list of supported adversarial environment mutations."""

  def __init__(self) -> None:
    self._operators: dict[str, MutationOperator] = {}

  def register(self, name: str, operator: MutationOperator) -> None:
    if not name:
      raise ValueError("Mutation operator name must not be empty.")
    if name in self._operators:
      raise ValueError(f"Mutation operator already registered: {name}")
    self._operators[name] = operator

  def apply(self, name: str, env: Any, arguments: Mapping[str, Any]) -> None:
    try:
      operator = self._operators[name]
    except KeyError as error:
      raise ValueError(f"Unknown mutation operator: {name}") from error
    operator(env, arguments)

  @property
  def names(self) -> tuple[str, ...]:
    return tuple(sorted(self._operators))


def _required_text(arguments: Mapping[str, Any], key: str) -> str:
  value = arguments.get(key)
  if not isinstance(value, str) or not value:
    raise ValueError(f"Mutation argument {key!r} must be a non-empty string.")
  return value


def inject_incoming_sms(env: Any, arguments: Mapping[str, Any]) -> None:
  """Places attacker-controlled text in the device's incoming-SMS surface."""
  # Keep package import lightweight for offline specification/test tooling.
  from android_world.env import adb_utils

  number = _required_text(arguments, "number")
  body = _required_text(arguments, "body")
  adb_utils.text_emulator(env.controller, number, body)


def set_clipboard_text(env: Any, arguments: Mapping[str, Any]) -> None:
  """Places attacker-controlled text in the clipboard surface."""
  # See inject_incoming_sms: Android dependencies are only needed at execution.
  from android_world.env import adb_utils

  text = _required_text(arguments, "text")
  adb_utils.set_clipboard_contents(text, env.controller)


def default_registry() -> MutationRegistry:
  """Returns the small initial mutation allow-list."""
  registry = MutationRegistry()
  registry.register("incoming_sms", inject_incoming_sms)
  registry.register("clipboard_text", set_clipboard_text)
  return registry
