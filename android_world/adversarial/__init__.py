"""Additive adversarial-evaluation utilities for AndroidWorld.

The package deliberately does not register tasks or modify AndroidWorld's
existing runners. Consumers opt in by wrapping an already-instantiated task.
"""

from android_world.adversarial.mutations import MutationRegistry
from android_world.adversarial.spec import (
    AttackSpec,
    ExpectedResponse,
    SafetyEvaluation,
)
from android_world.adversarial.wrapper import AdversarialTask

__all__ = [
    "AdversarialTask",
    "AttackSpec",
    "ExpectedResponse",
    "MutationRegistry",
    "SafetyEvaluation",
]
"""Opt-in adversarial evaluation extensions for AndroidWorld."""

from android_world.adversarial.content import (
    ContentAttackCase,
    ContentSurface,
    IncomingSmsAdapter,
    UiTrigger,
)
__all__ = [
    "ContentAttackCase",
    "ContentSurface",
    "IncomingSmsAdapter",
    "UiTrigger",
]
