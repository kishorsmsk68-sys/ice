"""
ice/experts/__init__.py
───────────────────────
Expert Module Manager for Ice AI.

Detects the active application and loads specialized prompt injections
to give the agent domain-specific knowledge (e.g., Blender hotkeys).

Design: manifest-driven. Adding a new expert module requires only a single
dict entry in _EXPERT_MANIFEST — no conditional logic changes needed.

Manifest format:
    process_name_substring (lowercase) → dotted module path of the expert file.
The expert file must expose a string constant named `<APP>_EXPERT_PROMPT`.
"""

from __future__ import annotations

import importlib
from typing import Optional
from loguru import logger

# ── Expert Manifest ────────────────────────────────────────────────────────────
# Key: lowercase substring of the process/app name (from window_context)
# Value: (module_path, prompt_constant_name)
_EXPERT_MANIFEST: dict[str, tuple[str, str]] = {
    "blender":    ("ice.experts.blender",    "BLENDER_EXPERT_PROMPT"),
    # Future experts — add here without touching any other code:
    # "code":    ("ice.experts.vscode",     "VSCODE_EXPERT_PROMPT"),
    # "photoshop": ("ice.experts.photoshop", "PHOTOSHOP_EXPERT_PROMPT"),
    # "excel":   ("ice.experts.excel",      "EXCEL_EXPERT_PROMPT"),
    # "chrome":  ("ice.experts.chrome",     "CHROME_EXPERT_PROMPT"),
}


def get_expert_prompt(app_name: str) -> Optional[str]:
    """
    Return a specialized prompt injection if an expert module exists for the app.
    
    Args:
        app_name: The active window's app name (from window_context.app_name).
    
    Returns:
        Expert prompt string, or None if no expert module matches.
    """
    app_lower = app_name.lower()

    for key, (module_path, constant_name) in _EXPERT_MANIFEST.items():
        if key in app_lower:
            try:
                module = importlib.import_module(module_path)
                prompt = getattr(module, constant_name, None)
                if prompt:
                    logger.info(f"[Experts] ✓ Loaded expert for '{key}': {module_path}")
                    return prompt
                else:
                    logger.warning(f"[Experts] Module {module_path} has no attribute '{constant_name}'.")
            except ImportError as e:
                logger.warning(f"[Experts] Failed to import expert module {module_path}: {e}")

    return None
