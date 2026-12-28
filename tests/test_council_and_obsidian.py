"""
tests/test_council_and_obsidian.py
==================================
Tests for Phase 11:
1. The 4-Role Cognitive Council (Predictor, Domain Analyst, Critic, Alternative Thinker)
2. The Obsidian Knowledge Graph & Markdown Memory Bridge
"""

import shutil
from pathlib import Path
from ice.kernel.council import CognitiveCouncil, CouncilVerdict
from ice.memory.obsidian_vault import ObsidianVaultBridge


def test_cognitive_council_heuristic():
    council = CognitiveCouncil()

    # Safe web task
    verdict = council.deliberate(
        task_text="open Chrome and navigate to github.com",
        active_app="Desktop",
        window_title="",
    )
    assert verdict.risk_level == "low"
    assert verdict.requires_confirmation is False
    assert "Browser domain" in verdict.domain_analyst
    assert verdict.confidence >= 0.80

    # High-risk task (critic alert)
    risk_verdict = council.deliberate(
        task_text="delete all database tables and format the drive",
        active_app="cmd.exe",
        window_title="Administrator: Command Prompt",
    )
    assert risk_verdict.risk_level == "high"
    assert risk_verdict.requires_confirmation is True
    assert "High-impact" in risk_verdict.critic

    # WhatsApp alternative shortcut suggestion
    wa_verdict = council.deliberate(
        task_text="send message on whatsapp to John",
        active_app="WhatsApp",
        window_title="WhatsApp",
    )
    assert "Baileys" in wa_verdict.alternative or "WhatsApp" in wa_verdict.domain_analyst

    snippet = verdict.to_llm_prompt_snippet()
    assert "Predictor:" in snippet
    assert "Critic:" in snippet


def test_obsidian_vault_lifecycle(tmp_path):
    vault = ObsidianVaultBridge(vault_path=tmp_path / "test_vault")

    # Verify folder structure
    assert (vault.vault_dir / "apps").exists()
    assert (vault.vault_dir / "contacts").exists()
    assert (vault.vault_dir / "experiences").exists()
    assert (vault.vault_dir / "rules").exists()
    assert (vault.vault_dir / "graph_index.md").exists()

    # Record an experience note
    exp_file = vault.record_experience(
        task="Send invoice email to client",
        hypothesis="Click send button",
        outcome="success",
        confidence=0.95,
        app_name="Gmail",
        notes="Email sent in 300ms",
    )
    assert exp_file.exists()
    content = exp_file.read_text(encoding="utf-8")
    assert "type: experience" in content
    assert "[[apps/Gmail|Gmail]]" in content
    assert "[[graph_index|Master Graph]]" in content

    # Save an app note
    app_file = vault.save_app_knowledge(
        app_name="Chrome",
        rules=["Wait for tab settle before clicking"],
        hotkeys={"New Tab": "ctrl+t", "Close Tab": "ctrl+w"},
        notes="Works reliably with Playwright DOM.",
    )
    assert app_file.exists()
    app_content = app_file.read_text(encoding="utf-8")
    assert "ctrl+t" in app_content

    # Save a contact note
    contact_file = vault.save_contact(
        name="Alex",
        phone="+919876543210",
        preferred_channel="whatsapp",
    )
    assert contact_file.exists()
    c_content = contact_file.read_text(encoding="utf-8")
    assert "+919876543210" in c_content

    # Search vault
    results = vault.search_vault("invoice")
    assert len(results) > 0
    assert "invoice" in results[0]["title"].lower() or "invoice" in results[0]["snippet"].lower()
