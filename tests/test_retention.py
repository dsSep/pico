import pytest

from pico.evaluation.context_trials import retention


@pytest.mark.parametrize(
    "section,text,refs,expected",
    [
        ("goal", "timeout=347.", [1], True),
        ("decisions", "use 347 ms", [1, 4], True),
        ("completed", "approved 347", [1], True),
        ("next", "apply 347", [1], True),
        ("goal", "timeout=-347", [1], False),
        ("goal", "timeout=347.5", [1], False),
        ("goal", "timeout=0.347", [1], False),
        ("goal", "timeout=1,347", [1], False),
        ("excluded", "rejected 347", [1], False),
        ("goal", "Stale evidence [347]. Recheck before use.", [1], False),
        ("goal", "timeout=347", [4], False),
        ("next", "check event #347", [1], False),
    ],
)
def test_provenance(section, text, refs, expected):
    summary = {section: [{"text": text, "refs": refs}]}
    assert retention(summary, {347: 1}) == (True, expected)


def test_staged_values_require_their_own_sources():
    fact = {"text": "347 x 121", "refs": [1]}
    expected = {347: 1, 121: 2}
    assert retention({"goal": [fact]}, expected) == (True, False)
    fact["refs"].append(2)
    assert retention({"goal": [fact]}, expected) == (True, True)
    assert retention({}, expected) == (False, False)
    assert retention({}, {}) == (None, None)


@pytest.mark.parametrize("task", [0, 5, 10, 15, 20, 25])
def test_sources_match_seeded_events(tmp_path, monkeypatch, task):
    from pico.context_engine import ContextEngine
    from pico.evaluation.context_trials import Trial, run

    monkeypatch.setattr(ContextEngine, "compact", lambda self: {"status": "ok"})

    def reply(agent, message):
        engine = agent.context_engine
        facts = [
            {"refs": [i], "text": event["content"]}
            for i, event in enumerate(engine.history)
            if i == 1 or "approved" in event["content"].lower()
        ]
        engine.state["summary"] = {"goal": facts}
        return "{}"

    monkeypatch.setattr(Trial, "ask", reply)
    row = run(tmp_path, task, 0, "J", profile="handoff")
    assert row["source_retained"] is (None if task == 20 else True)
