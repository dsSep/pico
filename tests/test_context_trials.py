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
