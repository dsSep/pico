import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from pico import FakeModelClient
from pico.compactor import FIELDS, compact
from pico.context_engine import ContextEngine
from pico.evaluation import context_trials
from pico.evaluation.context_trials import Client, TrialStopped


def facts():
    data = {k: [] for k in FIELDS}
    data["goal"] = [{"text": "keep timeout 347", "refs": [0]}]
    data["next"] = [{"text": "verify exact value", "refs": [1]}]
    return data


def exercise(raw, adaptive=True, minimum=""):
    agent = SimpleNamespace(
        max_new_tokens=512,
        session={"history": []},
        model_client=FakeModelClient([raw]),
        session_store=Mock(),
        redact_text=str,
        current_task_state=None,
    )
    engine = ContextEngine(agent, 4096, counter=len, adaptive_handoff=adaptive)
    engine.minimum = minimum
    result = compact(
        engine, [(0, "keep timeout 347" + "x" * 800), (1, "verify" + "y" * 800)]
    )
    return engine, result


@pytest.mark.parametrize(
    "case", ["clean", "fenced", "missing_optional", "singleton", "integer", "duplicate"]
)
def test_repair_preserves_facts(case):
    data = facts()
    if case == "missing_optional":
        del data["excluded"]
    if case == "singleton":
        data["next"] = data["next"][0]
    if case == "integer":
        data["goal"][0]["refs"] = 0
    if case == "duplicate":
        data["goal"] *= 35
    raw = json.dumps(data)
    if case == "fenced":
        raw = "```json\n" + raw + "\n```"
    _, old = exercise(raw, False)
    assert (old["status"] == "ok") == (case == "clean")
    engine, new = exercise(raw)
    assert new["status"] == "ok"
    assert engine.state["summary"] == facts()
    assert len(engine.agent.model_client.prompts) == 1


@pytest.mark.parametrize(
    "case",
    [
        "fabricated",
        "boolean",
        "duplicate_key",
        "missing_goal",
        "unknown",
        "broken",
        "oversized",
    ],
)
def test_untrusted_handoff_keeps_cursor(case):
    data = facts()
    if case == "fabricated":
        data["next"][0]["refs"] = [0, 99]
    if case == "boolean":
        data["next"][0]["refs"] = True
    if case == "missing_goal":
        del data["goal"]
    if case == "unknown":
        data["unverified"] = ["missing source"]
    if case == "oversized":
        data["goal"][0]["text"] += "z" * 1000
    raw = json.dumps(data)
    if case == "broken":
        raw = raw[:-1]
    if case == "duplicate_key":
        raw = '{"goal":[],' + raw[1:]
    engine, result = exercise(raw)
    assert result["status"] == "fallback"
    assert engine.state["cursor"] == 0
    engine.agent.session_store.save.assert_not_called()


def test_shrink_and_stop_before_inference():
    raw = json.dumps(facts())
    _, large = exercise(raw)
    _, small = exercise(raw, minimum="m" * 2600)
    assert small["summary_limit"] < large["summary_limit"]
    engine, result = exercise(raw, minimum="m" * 3000)
    assert result["reason"] == "no room"
    assert not engine.agent.model_client.prompts


def test_auth_failure_stops_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(context_trials, "STOP", threading.Event())
    monkeypatch.setenv("PICO_DEEPSEEK_API_KEY", "fake")
    urlopen = Mock(
        side_effect=HTTPError("https://example.invalid", 401, "denied", {}, None)
    )
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    client = Client()
    client.root = tmp_path
    for _ in range(2):
        with pytest.raises(TrialStopped):
            client.complete("test", 100)
    assert urlopen.call_count == 1


def test_repeated_handoffs_keep_valid_prior_sources_only():
    first = facts()
    second = facts()
    second["completed"] = [{"text": "applied 347", "refs": [2]}]
    engine, _ = exercise(json.dumps(first))
    engine.agent.model_client = FakeModelClient([json.dumps(second)])
    attempt = compact(engine, [(2, "applied 347" + "z" * 1000)])
    assert attempt["status"] == "ok"
    assert "Allowed refs: [0, 1, 2]" in engine.agent.model_client.prompts[0]
    assert engine.state["summary"] == second and engine.state["cursor"] == 3
    # A future event ID mixed with a valid prior ID must invalidate the whole candidate.
    second["next"][0]["refs"] = [1, 4]
    engine.agent.model_client = FakeModelClient([json.dumps(second)])
    failure = compact(engine, [(3, "verify" + "a" * 1000)])
    assert failure["reason"] == "unknown reference"
    assert engine.state["cursor"] == 3
    assert engine.state["summary"]["next"][0]["refs"] == [1]
