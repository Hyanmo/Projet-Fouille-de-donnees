"""One-shot GPU selection; the uploaded script has no access to Olist files."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

from .grounded_reply import MODEL


class SelectorUnavailable(RuntimeError):
    """No verified GPU response was obtained."""


def executable():
    candidate = os.environ.get("OLIST_COLAB_CLI") or shutil.which("colab")
    if not candidate:
        candidate = str(Path.home() / ".local/bin/colab")
    path = Path(candidate).expanduser()
    return str(path.resolve()) if path.is_file() and os.access(path, os.X_OK) else None


class ColabSelector:
    """Accept only a component-choice prompt built by the controlled caller."""

    def __init__(self, binary):
        self.binary = binary
        self.trace = None

    def __call__(self, prompt):
        session = "olist-" + uuid4().hex[:12]
        script = Path(__file__).with_name("grounded_reply.py")
        command = [
            self.binary, "run", "--gpu", "T4", "--session", session,
            "--timeout", "150", "--env", "HF_HUB_DISABLE_XET=1",
            "--env", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
            str(script), "--select", prompt,
        ]
        try:
            completed = subprocess.run(command, cwd=script.parent, timeout=240,
                                       capture_output=True, text=True, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            # The normal path ends the ephemeral session. On interruption, try
            # cleanup for this session only, never for another user's runtime.
            try:
                subprocess.run([self.binary, "stop", "-s", session], timeout=30,
                               capture_output=True, check=False)
            except (OSError, subprocess.SubprocessError):
                pass
            raise SelectorUnavailable("Colab did not complete") from exc

        try:
            lines = [line.removeprefix("OLIST_SELECTOR ") for line in completed.stdout.splitlines()
                     if line.startswith("OLIST_SELECTOR ")]
            if len(lines) != 1:
                raise ValueError("Expected exactly one selector result")
            result = json.loads(lines[0])
            if (not isinstance(result.get("device"), str) or "T4" not in result["device"]
                    or result.get("model") != MODEL or not isinstance(result.get("choice"), str)):
                raise ValueError("Unexpected GPU response")
        except (AttributeError, TypeError, ValueError) as exc:
            raise SelectorUnavailable("GPU result not verified") from exc
        self.trace = {"model": result["model"], "device": result["device"]}
        return result["choice"]
