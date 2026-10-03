"""
ice/lab/export/scanner.py
==========================
Secret / credential scanner.

Scans every string field in a dataset example or raw text block for
patterns that look like credentials, API keys, tokens, cookies, or
other sensitive runtime state.

Rules fire on regex patterns only — no network calls, no LLM judges.

If ANY pattern fires, the example is BLOCKED from the bundle.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Pattern library
# ---------------------------------------------------------------------------

_PATTERNS: List[Tuple[str, re.Pattern]] = [
    # Generic high-entropy bearer tokens / API keys
    ("BEARER_TOKEN",        re.compile(r'Bearer\s+[A-Za-z0-9\-_\.]{20,}', re.I)),
    ("GENERIC_API_KEY",     re.compile(r'(?:api[_\-]?key|apikey)\s*[:=]\s*["\']?[A-Za-z0-9\-_]{16,}', re.I)),
    # OpenAI
    ("OPENAI_KEY",          re.compile(r'sk-[A-Za-z0-9]{20,}')),
    # Google / GCP
    ("GOOGLE_API_KEY",      re.compile(r'AIza[0-9A-Za-z\-_]{35}')),
    ("GCP_SERVICE_ACCOUNT", re.compile(r'"type"\s*:\s*"service_account"')),
    # GitHub / GitLab tokens
    ("GITHUB_TOKEN",        re.compile(r'gh[pousr]_[A-Za-z0-9]{36,}')),
    ("GITLAB_TOKEN",        re.compile(r'glpat-[A-Za-z0-9\-_]{20,}')),
    # AWS
    ("AWS_ACCESS_KEY",      re.compile(r'AKIA[0-9A-Z]{16}')),
    ("AWS_SECRET",          re.compile(r'(?:aws_secret|secret_access_key)\s*[:=]\s*["\']?[A-Za-z0-9/+=]{20,}', re.I)),
    # Passwords in common formats
    ("PASSWORD_FIELD",      re.compile(r'(?:password|passwd|pwd)\s*[:=]\s*["\'][^"\']{6,}["\']', re.I)),
    # JWT
    ("JWT",                 re.compile(r'eyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+')),
    # HTTP cookies
    ("COOKIE_HEADER",       re.compile(r'Cookie\s*:\s*.{8,}', re.I)),
    ("SET_COOKIE",          re.compile(r'Set-Cookie\s*:\s*.{8,}', re.I)),
    # Anthropic
    ("ANTHROPIC_KEY",       re.compile(r'sk-ant-[A-Za-z0-9\-_]{40,}')),
    # HuggingFace
    ("HF_TOKEN",            re.compile(r'hf_[A-Za-z0-9]{30,}')),
    # Generic "secret" label
    ("SECRET_LABEL",        re.compile(r'(?:secret|token|credential)\s*[:=]\s*["\'][^"\']{8,}["\']', re.I)),
    # SSH private key header
    ("SSH_PRIVATE_KEY",     re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')),
    # Windows registry paths that may contain sensitive material
    ("WIN_REGISTRY_CRED",   re.compile(r'HKEY_[A-Z_]+\\.*(?:password|credential|secret)', re.I)),
    # Email addresses (privacy — not a secret per se but should not leak)
    ("EMAIL_ADDRESS",       re.compile(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}')),
]


@dataclass
class ScanResult:
    clean: bool
    findings: List[str]

    @property
    def summary(self) -> str:
        if self.clean:
            return "CLEAN"
        return "BLOCKED: " + "; ".join(self.findings)


class SecretScanner:
    """
    Scan arbitrary text or a JSON-serialisable object for credential patterns.
    """

    def scan_text(self, text: str) -> ScanResult:
        findings: List[str] = []
        for name, pattern in _PATTERNS:
            if pattern.search(text):
                findings.append(name)
        return ScanResult(clean=len(findings) == 0, findings=findings)

    def scan_object(self, obj: Any) -> ScanResult:
        """Recursively scan all string values in a dict/list/scalar."""
        text = self._flatten(obj)
        return self.scan_text(text)

    def scan_file(self, path: str) -> ScanResult:
        with open(path, encoding="utf-8", errors="replace") as fh:
            content = fh.read()
        return self.scan_text(content)

    @staticmethod
    def _flatten(obj: Any) -> str:
        if isinstance(obj, str):
            return obj
        if isinstance(obj, dict):
            return " ".join(
                SecretScanner._flatten(v) for v in obj.values()
            )
        if isinstance(obj, (list, tuple)):
            return " ".join(SecretScanner._flatten(v) for v in obj)
        return str(obj)
