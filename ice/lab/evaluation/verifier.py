"""
ice/lab/evaluation/verifier.py
================================
Deterministic rule-based state verifier.

Evaluates postcondition dictionaries without calling an LLM.
Supported rule keys:
  file_exists             str  → path relative to working_dir
  file_content_contains   {path: str, text: str}
  file_absent             str  → path must NOT exist
  process_exists          str  → process image name (e.g. "chrome.exe")
  env_var_equals          {name: str, value: str}
"""
from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, Optional


class VerificationResult:
    def __init__(self, passed: bool, reason: str = "") -> None:
        self.passed = passed
        self.reason = reason

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        return f"VerificationResult(passed={self.passed}, reason={self.reason!r})"


class DeterministicVerifier:
    """
    Check postcondition rules without side-effects.
    working_dir is the per-trial isolation directory for file rules.
    """

    def __init__(self, working_dir: str = "") -> None:
        self.working_dir = working_dir

    def verify(self, postconditions: Dict[str, Any]) -> VerificationResult:
        if not postconditions:
            return VerificationResult(True, "No postconditions defined")

        for rule, value in postconditions.items():
            result = self._check_rule(rule, value)
            if not result.passed:
                return result

        return VerificationResult(True, "All postconditions satisfied")

    # ------------------------------------------------------------------
    # Private rule checkers
    # ------------------------------------------------------------------

    def _check_rule(self, rule: str, value: Any) -> VerificationResult:
        handlers = {
            "file_exists": self._file_exists,
            "file_absent": self._file_absent,
            "file_content_contains": self._file_content_contains,
            "process_exists": self._process_exists,
            "env_var_equals": self._env_var_equals,
        }
        handler = handlers.get(rule)
        if handler is None:
            return VerificationResult(False, f"Unknown postcondition rule: {rule!r}")
        return handler(value)

    def _resolve(self, path: str) -> str:
        """Resolve a path relative to working_dir if not absolute."""
        if os.path.isabs(path):
            return path
        return os.path.join(self.working_dir, path) if self.working_dir else path

    def _file_exists(self, path: str) -> VerificationResult:
        full = self._resolve(path)
        if os.path.exists(full):
            return VerificationResult(True, f"File exists: {full}")
        return VerificationResult(False, f"Expected file missing: {full}")

    def _file_absent(self, path: str) -> VerificationResult:
        full = self._resolve(path)
        if not os.path.exists(full):
            return VerificationResult(True, f"File absent as expected: {full}")
        return VerificationResult(False, f"File unexpectedly present: {full}")

    def _file_content_contains(self, value: Dict[str, str]) -> VerificationResult:
        path = value.get("path", "")
        text = value.get("text", "")
        full = self._resolve(path)
        try:
            with open(full, encoding="utf-8") as fh:
                content = fh.read()
            if text in content:
                return VerificationResult(True, f"Found expected text in {full}")
            return VerificationResult(False, f"Expected text {text!r} not found in {full}")
        except FileNotFoundError:
            return VerificationResult(False, f"File not found for content check: {full}")
        except Exception as exc:
            return VerificationResult(False, f"Read error on {full}: {exc}")

    def _process_exists(self, image_name: str) -> VerificationResult:
        try:
            result = subprocess.run(
                ["tasklist", "/FI", f"IMAGENAME eq {image_name}"],
                capture_output=True, text=True, timeout=5
            )
            if image_name.lower() in result.stdout.lower():
                return VerificationResult(True, f"Process running: {image_name}")
            return VerificationResult(False, f"Process not found: {image_name}")
        except Exception as exc:
            return VerificationResult(False, f"tasklist error: {exc}")

    def _env_var_equals(self, value: Dict[str, str]) -> VerificationResult:
        name = value.get("name", "")
        expected = value.get("value", "")
        actual = os.environ.get(name)
        if actual == expected:
            return VerificationResult(True, f"Env {name}={expected!r}")
        return VerificationResult(False, f"Env {name}: expected {expected!r}, got {actual!r}")
