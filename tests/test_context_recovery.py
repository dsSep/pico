"""Replay a partially omitted search result, including negative controls."""

import json
from unittest.mock import Mock

import pytest

from pico.context_engine import ContextEngine
from scripts.context_recovery import cases, exercise


@pytest.mark.parametrize("auto", [False, True])
def test_recovery_after_session_reload(auto):
    for body, focus, facts in cases():
        engine, _ = exercise(body, focus, facts, auto)
        agent = engine.agent
        agent.session = json.loads(json.dumps(agent.session, sort_keys=True))
        resumed = ContextEngine(agent, 4096)
        prompt, meta = resumed.build("continue")
        assert all(prompt.count(f) == 1 for f in facts)
        assert meta["restored_search_lines"] == 2
        assert len(agent.model_client.prompts) == 1


def test_no_duplicate_across_summary_sections():
    body, focus, facts = next(cases())
    engine, _ = exercise(body, focus, facts, False, keep=3)
    prompt, meta = engine.build("continue")
    assert meta["restored_search_lines"] == 0
    assert all(prompt.count(f) == 1 for f in facts)


@pytest.mark.parametrize(
    "case", ["changed", "edit", "wrong", "focus", "masked", "budget", "invalid"]
)
def test_refuse_unverified_or_unaffordable_lines(case):
    body, focus, facts = next(cases())
    engine, snapshot = exercise(
        body, focus, facts, False, ref=0 if case == "wrong" else 1
    )
    request = "continue"
    if case == "changed":
        snapshot["cart.py"] = "new"
    elif case == "edit":
        engine.history[1]["content"] = "edited"
    elif case == "focus":
        request = "inspect payments"
    elif case == "masked":
        engine.agent.redact_text = lambda s: s.replace("checkout", "hidden")
    elif case == "budget":
        engine.agent.prefix = "x" * 2750
    elif case == "invalid":
        engine.state["search_lines"] = [1, "invalid"]
    prompt, meta = engine.build(request)
    engine.budget.check(prompt)
    assert not any(f in prompt for f in facts[1:])
    assert not meta["restored_search_lines"]


def test_capture_scan_count():
    body, focus, facts = next(cases())
    engine, _ = exercise(body, focus, facts, False)
    agent = engine.agent
    agent.capture_workspace_snapshot = Mock(wraps=agent.capture_workspace_snapshot)
    engine.build("continue")
    assert agent.capture_workspace_snapshot.call_count == 1


@pytest.mark.parametrize("ambiguous", [False, True])
def test_capture_without_recoverable_lines_never_scans(ambiguous):
    body, focus, facts = next(cases())
    engine, _ = exercise(body, focus, facts, False)
    engine.agent.capture_workspace_snapshot = Mock(side_effect=AssertionError)
    text = body + "\nother.py:5:def checkout(value):" if ambiguous else facts[0]
    engine.evidence.capture("search", {"pattern": "checkout"}, text)
    assert engine.evidence.pending is None


def test_no_duplicate_search_body_and_stale_manual_recovery():
    body, focus, facts = next(cases())
    engine, _ = exercise(body, focus, facts, False)
    event = engine.history[1]
    assert "body" not in event["evidence"]
    assert facts[0] in engine.evidence.recover({"event": 1})
    event["content"] = "different"
    assert "Stale evidence" in engine.evidence.recover({"event": 1})


def test_corrupted_index_never_promotes_arbitrary_line():
    body, focus, facts = next(cases())
    engine, _ = exercise(body, focus, facts, False)
    engine.state["search_lines"][-1] = 0
    assert engine.build("continue")[1]["restored_search_lines"] == 0
