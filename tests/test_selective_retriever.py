"""Tests for SelectiveChatRetriever multi-signal sorting and token budgeting."""

from __future__ import annotations

from pathlib import Path

from ice.memory.selective_retriever import SelectiveChatRetriever


def test_selective_retrieval_ranks_relevant_recent_and_pinned_first(tmp_path):
    mem = SelectiveChatRetriever(db_path=tmp_path / "chat_mem.db")
    base_ts = 1_700_000_000.0

    # Unrelated noise turn
    mem.add_turn("user", "buy milk and eggs tomorrow morning", topic="life", ts=base_ts + 100)
    # Older relevant turn
    mem.add_turn(
        "user",
        "create a mondstadt kingdom with winged statue",
        topic="3d",
        ts=base_ts - 30 * 86400,
    )
    # Newer relevant turn (should outrank older turn)
    mem.add_turn(
        "user",
        "mondstadt statue should be gold with glowing cyan orb and 52 houses",
        topic="3d",
        ts=base_ts + 50,
    )
    # Pinned idea with matching topic
    mem.add_turn(
        "memory",
        "Use Three.js for colorful mondstadt scenes and Sculta for CAD parts",
        topic="3d",
        importance=3.0,
        pinned=True,
        ts=base_ts,
    )

    hits = mem.retrieve("mondstadt statue", topic="3d", top_k=3, max_chars=600, now=base_ts + 120)
    assert len(hits) == 3
    assert all("milk" not in h.text for h in hits)
    # Pinned + relevant item should be #1
    assert hits[0].pinned is True
    # Newer non-pinned relevant item should beat older non-pinned relevant item
    non_pinned = [h for h in hits if not h.pinned]
    assert "52 houses" in non_pinned[0].text


def test_selective_retrieval_enforces_budget_and_dedupes(tmp_path):
    mem = SelectiveChatRetriever(db_path=tmp_path / "budget.db")
    mem.add_turn("user", "sculta cad export glb bracket", topic="3d")
    mem.add_turn("user", "sculta cad export glb bracket", topic="3d")  # duplicate
    mem.add_turn("user", "sculta bevel " + ("x" * 500), topic="3d")  # huge turn

    hits = mem.retrieve("sculta", top_k=5, max_chars=250)
    assert len(hits) == 1
    assert "bracket" in hits[0].text

    ctx = mem.format_context("sculta", top_k=3, max_chars=250)
    assert ctx.startswith("Relevant memory:")
    assert "bracket" in ctx


def test_seed_from_idea_bank_markdown(tmp_path):
    mem = SelectiveChatRetriever(db_path=tmp_path / "ideas.db")
    idea_bank = Path(__file__).resolve().parents[1] / "IDEA_BANK.md"
    if idea_bank.exists():
        count = mem.seed_from_markdown(idea_bank, topic="idea", pinned=True)
        assert count >= 3
        hits = mem.retrieve("youtube rss social media", topic="idea", top_k=2)
        assert len(hits) >= 1
        assert "social" in hits[0].text.lower() or "youtube" in hits[0].text.lower()
