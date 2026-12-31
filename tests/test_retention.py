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


def test_analysis_counts_committed_restorations_only():
    from pico.evaluation.context_analysis import analyze
    from pico.evaluation.context_trials import CATEGORIES

    rows = []
    for task in range(30):
        cat = CATEGORIES[task // 5]
        for arm in "IJ":
            for repeat in range(5):
                ok = repeat != 0
                rows.append(
                    {
                        "profile": "handoff",
                        "task": task,
                        "category": cat,
                        "arm": arm,
                        "repeat": repeat,
                        "calls": [
                            {
                                "id": len(rows),
                                "compact": True,
                                "offpeak": 0,
                                "input_tokens": 42,
                                "output_tokens": 5,
                                "cached_tokens": 0,
                            }
                        ],
                        "compactions": ["ok" if ok else "fallback"],
                        "audit": [{"carried_facts": int(arm == "J"), "repairs": 0}],
                        "source_retained": None if cat == "drift" else ok,
                        "retained": None if cat == "drift" else True,
                        "stale": False,
                        "success": ok,
                        "wrong_value": False,
                        "recovered": False,
                        "elapsed": 1,
                        "refreshed": 0,
                        "folded": 0,
                        "tools": 0,
                        "redundant": 0,
                        "fallbacks": [],
                    }
                )
    arms = analyze(rows)["arms"]
    assert arms["I"]["carried_facts"] == 0
    assert arms["J"]["carried_facts"] == 120
    assert arms["J"]["source_retained"] == 100
    assert arms["J"]["checked"] == arms["J"]["retained"] == 125
    rows[0]["source_retained"] = None
    with pytest.raises(ValueError, match="denominator"):
        analyze(rows)
    del rows[0]["source_retained"]
    with pytest.raises(ValueError, match="mixed retention"):
        analyze(rows)
