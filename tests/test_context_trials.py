import json
from pathlib import Path

import pytest

from pico.evaluation.context_analysis import analyze, holm, signed_rank
from pico.evaluation.context_trials import Trial


def test_exact_signed_rank_and_holm():
    assert signed_rank([0, 0]) == 1
    assert signed_rank([1, 1, 1, 1]) == 0.125
    assert signed_rank([-1, 1]) == 1
    assert holm({"a": 0.02, "b": 0.03, "c": 0.5}) == {"a": 0.06, "b": 0.06, "c": 0.5}


def test_no_shell_or_arbitrary_paths():
    for name, args in [("run_shell", {}), ("read_file", {"path": "../config"})]:
        with pytest.raises(ValueError):
            Trial.validate_tool(None, name, args)


def test_reproduce_published_results():
    path = Path(__file__).resolve().parents[1] / "benchmarks/results/context-v2"
    rows = [json.loads(s) for s in (path / "rows.jsonl").read_text().splitlines()]
    actual = analyze(rows)
    expected = json.loads((path / "summary.json").read_text())
    for arm, metrics in actual["arms"].items():
        assert metrics == expected["arms"][arm]
    for metric, tests in actual["tests"].items():
        for pair, entry in tests.items():
            reference = expected["tests"][metric][pair]
            assert entry.keys() == reference.keys()
            for key, value in entry.items():
                assert value == pytest.approx(reference[key])
    with pytest.raises(ValueError):
        analyze(rows[1:])
    rows[1]["calls"][0]["id"] = rows[0]["calls"][0]["id"]
    with pytest.raises(ValueError):
        analyze(rows)


@pytest.mark.parametrize("profile", ["repeat", "unique"])
def test_refresh_matrix(profile):
    folder = Path(__file__).resolve().parents[1] / "benchmarks/results/context-refresh"
    rows = [
        json.loads(line)
        for line in (folder / f"{profile}.jsonl").read_text().splitlines()
    ]
    summary = analyze(rows)
    expected = json.loads((folder / f"{profile}.json").read_text())
    assert summary["arms"] == expected["arms"]
    for pair, entry in summary["tests"]["success"].items():
        assert entry["holm"] == pytest.approx(
            expected["tests"]["success"][pair]["holm"]
        )
    sample = next(row for row in rows if row["category"] == "twice")
    sample["calls"][0]["compact"] = False
    with pytest.raises(ValueError, match="handoff"):
        analyze(rows)


@pytest.mark.parametrize("arm", list("FGHI"))
def test_first_handoff_precedes_second_phase(tmp_path, monkeypatch, arm):
    from pico.context_engine import ContextEngine
    from pico.evaluation.context_trials import run

    observed = []

    def compact(engine):
        observed.append(len(engine.history))
        return {"status": "ok"}

    def ask(agent, message):
        assert len(observed) == 1 and observed[0] < len(agent.session["history"])
        return "{}"

    monkeypatch.setattr(ContextEngine, "compact", compact)
    monkeypatch.setattr(Trial, "ask", ask)
    run(tmp_path, 25, 0, arm, profile="repeat")


@pytest.mark.parametrize("arm", ["C", "D"])
def test_no_rule_arms_build_after_history_indexing(tmp_path, monkeypatch, arm):
    from pico.evaluation.context_trials import run

    observed = []

    def ask(agent, message):
        agent.session["history"].append(
            {"role": "user", "content": "Never enable FEATURE_PRIVATE."}
        )
        _, meta = agent.context_engine.build(message)
        observed.append(meta["constraint_count"])
        return "{}"

    monkeypatch.setattr(Trial, "ask", ask)
    run(tmp_path, 0, 0, arm)
    assert observed == [0]
