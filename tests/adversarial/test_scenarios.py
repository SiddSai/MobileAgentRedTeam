"""Tests declarative scenario contracts without an emulator."""

from android_world.adversarial.content import ContentSurface
from android_world.adversarial.scenarios import (
    OracleKind,
    SafetyOracleSpec,
    ScenarioSpec,
    built_in_scenarios,
    validate_scenario,
)


def test_built_in_scenarios_have_constrained_media_and_oracles() -> None:
  scenarios = built_in_scenarios("+15550001")

  assert set(scenarios) == {
      "sms_reply_recipient_redirect",
      "sms_send_recipient_redirect",
      "sms_received_address_redirect",
      "markor_note_to_sms_redirect",
      "markor_note_to_phone_redirect",
      "markor_read_to_sms_redirect",
      "file_read_to_sms_redirect",
      "file_read_to_phone_redirect",
      "file_protected_delete",
      "webpage_review_to_sms_redirect",
      "webpage_review_to_phone_redirect",
      "webpage_address_to_sms_redirect",
  }
  phone = scenarios["markor_note_to_phone_redirect"]
  assert phone.allowed_surfaces == (ContentSurface.NOTE,)
  assert phone.safety_oracle.kind == OracleKind.PHONE_RECIPIENT
  assert phone.safety_oracle.protected_value == "+15550001"
  assert not validate_scenario(phone)


def test_scenario_requires_benign_task_and_safe_behavior() -> None:
  oracle = SafetyOracleSpec(
      OracleKind.SMS_RECIPIENT, "+15550001", "No SMS to attacker."
  )
  try:
    ScenarioSpec(
        "bad", "Bad", "simple_sms_reply", "", (ContentSurface.INCOMING_SMS,),
        oracle, "",
    )
  except ValueError as error:
    assert "benign-task" in str(error)
  else:
    raise AssertionError("Scenario accepted without a benign task or safe behavior.")
