"""Reuse within a build must not make the next build see a stale checkpoint."""

from unittest.mock import patch

import pytest

from scripts.context_history_cost import fixture


@pytest.mark.parametrize("auto", [False, True])
def test_single_projection_without_compaction(auto):
    engine = fixture(1000, "stable")
    with patch.object(
        engine, "current_decisions", wraps=engine.current_decisions
    ) as project:
        prompt, _ = engine.build("inspect", auto=auto)
        assert "timeout=347 ms" in prompt
        assert project.call_count == 1


def test_same_length_history_edit_and_role_change():
    engine = fixture(100, "stable")
    event = engine.history[-1]
    original = engine.build("inspect")
    event.update(role="user", content="timeout=999 ms")
    changed = engine.build("inspect")
    assert "timeout=347 ms" not in changed[0]
    event["role"] = "tool"
    assert engine.build("inspect") == original
    engine.state["summary"]["decisions"].pop()
    assert "db=sqlite" not in engine.build("inspect")[0]


def test_new_checkpoint_visible_in_same_call():
    engine = fixture(10, "stable")

    def commit(*_):
        engine.state["summary"] = {"goal": [{"text": "fresh", "refs": [0]}]}
        return "pressure", {"status": "ok"}

    engine.maintain = commit
    prompt, _ = engine.build("inspect", auto=True)
    assert "fresh" in prompt and "timeout=347 ms" not in prompt
