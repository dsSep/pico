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


@pytest.mark.parametrize("message", ["inspect", "continue"])
def test_covered_tools_are_not_scanned_twice(message):
    class History(list):
        reads = 0

        def __getitem__(self, index):
            self.reads += 1
            return super().__getitem__(index)

    engine = fixture(10000, "stable")
    history = History(engine.history)
    engine.agent.session["history"] = history
    prompt, _ = engine.build(message)
    assert "timeout=347 ms" in prompt
    assert history.reads < 50


def test_index_includes_current_user_and_does_not_escape_build():
    engine = fixture(100, "stable")
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    prompt, _ = engine.build("timeout=999 ms")
    assert "timeout=347 ms" not in prompt
    assert prompt.count("timeout=999 ms") == 1
    engine.history.pop()
    assert "timeout=347 ms" in engine.summary_text()


@pytest.mark.parametrize("mode", ["stable", "empty", "changed"])
@pytest.mark.parametrize(
    "request_text", ["continue", "请继续。", "inspect", "continue with 999"]
)
def test_index_matches_reverse_search_including_checkpoint_boundary(mode, request_text):
    engine = fixture(64, mode)
    expected = request_text
    if request_text in ("continue", "请继续。"):
        expected = engine.handoff_focus("", continuing=True) or request_text
    with patch.object(engine, "events", wraps=engine.events) as events:
        engine.build(request_text)
        events.assert_called_once_with(expected)
    engine.history.append({"role": "user", "content": "specific detail"})
    with patch.object(engine, "events", wraps=engine.events) as events:
        engine.build("continue")
        events.assert_called_once_with("specific detail")


def test_repeated_instructions_and_mixed_continuations_after_edit():
    engine = fixture(8, "stable")
    engine.history.extend(
        {"role": "user", "content": text}
        for text in ("alpha", "beta", "alpha", "continue", "go on", "continue")
    )
    for expected in ("alpha", "beta"):
        with patch.object(engine, "events", wraps=engine.events) as events:
            engine.build("inspect")
            engine.build("continue")
            assert events.call_args.args == (expected,)
        engine.history[-4]["content"] = "proceed"
