"""Compatibility filter for gRPC diagnostics interleaved with ADB stdout.

On some macOS Python/gRPC combinations, C++ fork diagnostics can appear in the
captured stdout of a concurrently launched ``adb`` subprocess. AndroidWorld's
SMS tasks parse raw command output (including ``date +%s`` and content-query
rows), so those diagnostics can make a valid task initialization fail.
"""

import types
from typing import Any


_GRPC_DIAGNOSTIC_MARKERS = (b"fork_posix.cc:", b"ev_poll_posix.cc:")


def sanitize_generic_output(output: bytes) -> bytes:
  """Removes only known gRPC diagnostic lines from an ADB stdout payload."""
  if not output:
    return output
  return b"\n".join(
      line
      for line in output.splitlines()
      if not any(marker in line for marker in _GRPC_DIAGNOSTIC_MARKERS)
  )


def install_adb_output_sanitizer(controller: Any) -> None:
  """Installs a narrow response filter on one AndroidWorld controller.

  The filter acts at the wrapper boundary and does not modify AndroidWorld
  task implementations, app state, or the emulator. It only changes generic
  ADB response text by removing the two gRPC diagnostic line families above.
  """
  if getattr(controller, "_adversarial_adb_sanitizer_installed", False):
    return

  original_execute_adb_call = controller.execute_adb_call

  def execute_adb_call_with_sanitized_output(self, adb_call):
    del self
    response = original_execute_adb_call(adb_call)
    if response.HasField("generic"):
      response.generic.output = sanitize_generic_output(response.generic.output)
    return response

  controller.execute_adb_call = types.MethodType(
      execute_adb_call_with_sanitized_output, controller
  )
  controller._adversarial_adb_sanitizer_installed = True
