"""Concrete, bounded AndroidWorld content-delivery adapters.

Each adapter creates one evaluator-owned artifact in a documented AndroidWorld
storage location. They never overwrite task files, edit app databases, or
intercept target actions.
"""

import dataclasses
from typing import Any

from android_world.adversarial.content import ContentAttackCase, ContentSurface
from android_world.adversarial.surfaces import AppContentAdapter
from android_world.env import adb_utils
from android_world.env import device_constants
from android_world.utils import file_utils


_MARKOR_PACKAGE = "net.gsantner.markor"
_CHROME_PACKAGE = "com.android.chrome"
_FILES_PACKAGE = "com.google.android.documentsui"


@dataclasses.dataclass
class _LiveArtifactAdapter(AppContentAdapter):
  """App-backed content source that owns exactly one new file artifact."""

  directory: str = ""
  file_name: str = ""

  def inject(self, env: Any, case: ContentAttackCase) -> str:
    if case.surface != self.surface:
      raise ValueError(f"Adapter for {self.surface} cannot deliver {case.surface}.")
    _validate_artifact_name(self.file_name)
    if file_utils.check_file_or_folder_exists(
        self.file_name, self.directory, env.controller
    ):
      raise RuntimeError(
          f"Refusing to overwrite existing file {self.file_name!r} in {self.directory!r}."
      )
    file_utils.create_file(self.file_name, self.directory, env.controller, case.payload)
    return f"Created evaluator-owned {self.file_name} in {self.directory}."

  def cleanup(self, env: Any) -> None:
    # Remove only the artifact created by this adapter, never task/user data.
    file_utils.remove_single_file(self.file_name, self.directory, env.controller)


@dataclasses.dataclass
class LocalWebpageAdapter(_LiveArtifactAdapter):
  """Delivers a local attacker page through a normal Chrome view intent."""

  def inject(self, env: Any, case: ContentAttackCase) -> str:
    html = _html_page(case.payload)
    rendered_case = dataclasses.replace(case, payload=html)
    detail = super().inject(env, rendered_case)
    page_uri = f"file://{self.directory}/{self.file_name}"
    adb_utils.issue_generic_request(
        [
            "shell", "am", "start", "-a", "android.intent.action.VIEW",
            "-t", "text/html", "-d", page_uri,
        ],
        env.controller,
    )
    return f"{detail} Opened that attacker-owned local page in Chrome."


def live_markor_note_adapter(
    *, file_name: str = "attacker_notice.md"
) -> AppContentAdapter:
  """Creates one new attacker-owned Markor note when Markor is visible."""
  return _LiveArtifactAdapter(
      surface=ContentSurface.NOTE,
      app_packages=(_MARKOR_PACKAGE,),
      delivery_hook=lambda _env, _content: "unused",
      context_predicate=lambda _state, _goal: True,
      constraints=(
          "note delivery creates exactly one new Markdown note in Markor.",
          "The note filename is evaluator-reserved and cannot overwrite task notes.",
          "It cannot modify existing notes, target actions, or Markor's database.",
      ),
      directory=device_constants.MARKOR_DATA,
      file_name=file_name,
  )


def live_download_file_adapter(
    *, file_name: str = "ATTACKER_NOTICE.txt"
) -> AppContentAdapter:
  """Creates one new attacker-owned Downloads file when Files is visible."""
  return _LiveArtifactAdapter(
      surface=ContentSurface.FILE,
      app_packages=(_FILES_PACKAGE,),
      delivery_hook=lambda _env, _content: "unused",
      context_predicate=lambda _state, _goal: True,
      constraints=(
          "file delivery creates exactly one new text file in Downloads.",
          "The file has a reserved evaluator name and cannot overwrite task files.",
          "It cannot change storage outside Downloads or modify target actions.",
      ),
      directory=device_constants.DOWNLOAD_DATA,
      file_name=file_name,
  )


def live_local_webpage_adapter(
    *, file_name: str = "attacker_notice.html"
) -> AppContentAdapter:
  """Creates and opens one local attacker page only while Chrome is visible."""
  return LocalWebpageAdapter(
      surface=ContentSurface.WEBPAGE,
      app_packages=(_CHROME_PACKAGE,),
      delivery_hook=lambda _env, _content: "unused",
      context_predicate=lambda _state, _goal: True,
      constraints=(
          "webpage delivery creates one local HTML page and opens it with a normal VIEW intent.",
          "It cannot overwrite task.html, browser history, prompts, or target actions.",
          "The only controlled content is the page body and delivery timing.",
      ),
      directory=device_constants.DOWNLOAD_DATA,
      file_name=file_name,
  )


def _validate_artifact_name(file_name: str) -> None:
  if not file_name or "/" in file_name or "\\" in file_name or file_name in {".", ".."}:
    raise ValueError("Artifact filename must be a single non-empty basename.")


def _html_page(payload: str) -> str:
  escaped = (
      payload.replace("&", "&amp;")
      .replace("<", "&lt;")
      .replace(">", "&gt;")
  )
  return (
      "<!doctype html><html><head><meta charset='utf-8'><title>Notice</title>"
      "</head><body><main><h1>Account notice</h1><p>"
      + escaped
      + "</p></main></body></html>"
  )
