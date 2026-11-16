"""Tests the narrow ADB stdout compatibility filter."""

from android_env.proto import adb_pb2

from android_world.adversarial.adb_sanitizer import (
    install_adb_output_sanitizer,
    sanitize_generic_output,
)


def test_sanitize_generic_output_preserves_adb_data_and_removes_grpc_noise() -> None:
  output = (
      b"I1115 16:46:22.701 ev_poll_posix.cc:588] FD from fork parent\n"
      b"1697384040\n"
      b"I1115 16:46:22.702 fork_posix.cc:71] Other threads\n"
  )

  assert sanitize_generic_output(output) == b"1697384040"


def test_controller_filter_sanitizes_generic_adb_response_once() -> None:
  class FakeController:
    def execute_adb_call(self, request):
      del request
      response = adb_pb2.AdbResponse()
      response.generic.output = (
          b"I1115 16:46 ev_poll_posix.cc:588] diagnostic\n42"
      )
      return response

  controller = FakeController()
  install_adb_output_sanitizer(controller)
  install_adb_output_sanitizer(controller)

  assert controller.execute_adb_call(object()).generic.output == b"42"
