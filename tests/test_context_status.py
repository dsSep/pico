"""Local status must not run the prompt builder or expose message contents."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from pico import FakeModelClient
from pico.context_engine import ContextEngine


def engine_with_history(reply="{}"):
    agent = SimpleNamespace(
        max_new_tokens=512,
        session={"history": []},
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        current_task_state=None,
        session_store=Mock(),
        redact_text=str,
        model_client=FakeModelClient([reply]),
    )
    engine = ContextEngine(agent, 4096)
    agent._build_prompt_and_metadata = lambda request: engine.build(request)
    return engine


def fill(engine):
    engine.history.append({"role": "user", "content": "Never expose USER_PRIVATE."})
    engine.history.extend(
        {"role": "tool", "name": "search", "content": f"LOG_PRIVATE {i}" + "x" * 900}
        for i in range(6)
    )


def report(engine):
    return json.loads(engine.command("/context"))


def test_inspect_before_first_request_is_read_only():
    engine = engine_with_history()
    before = deepcopy(engine.agent.session)
    data = report(engine)
    assert engine.agent.session == before and not engine.last
    assert data["input_estimate"] is None and data["input_limit"] == engine.budget.limit


def test_inspect_preserves_prompt_and_evidence():
    engine = engine_with_history()
    fill(engine)
    _, meta = engine.build("Inspect USER_PRIVATE", auto=True)
    before = deepcopy(engine.last)
    engine.evidence.cache["PATH_PRIVATE"] = "hash"
    engine.history.append({"role": "assistant", "content": "response"})
    data = report(engine)
    assert engine.last == before and engine.evidence.cache == {"PATH_PRIVATE": "hash"}
    assert data["input_estimate"] == meta["input_estimate"]
    assert data["last_compaction"]["status"] == "fallback"
    assert "PRIVATE" not in json.dumps(data)
    assert report(engine) == data
    assert len(engine.agent.model_client.prompts) == 1


def test_preview_does_not_overwrite_last_action():
    engine = engine_with_history()
    _, meta = engine.build("a" * 1400, auto=True)
    engine.build("preview")
    data = report(engine)
    assert data["input_estimate"] == meta["input_estimate"]
    assert data["source"] == "last_action"


def test_inspect_when_pins_exceed_window():
    engine = engine_with_history()
    engine.pin("PRIVATE" * 500)
    assert report(engine)["input_estimate"] is None
    assert not engine.agent.model_client.prompts


def test_manual_attempt_separate_from_last_prompt():
    raw = json.dumps(
        {
            "goal": [{"text": "PRIVATE", "refs": [0]}],
            "next": [{"text": "check", "refs": [1]}],
        }
    )
    engine = engine_with_history(raw)
    fill(engine)
    _, meta = engine.build("preview")
    result = engine.compact("PRIVATE_FOCUS")
    assert result["status"] == "ok"
    data = report(engine)
    assert data["cursor"] == result["cursor"] and data["prompt_cursor"] == 0
    assert data["input_estimate"] == meta["input_estimate"]
    assert data["last_compaction"]["manual"] and "PRIVATE" not in json.dumps(data)
    engine.reset()
    assert report(engine)["last_compaction"] is None


def test_provider_strings_never_reach_status():
    engine = engine_with_history()
    fill(engine)
    engine.agent.model_client.last_completion_metadata = {
        "input_tokens": "PRIVATE_BODY",
        "output_tokens": 19,
        "cached_tokens": {"PRIVATE": 1},
    }
    engine.compact()
    data = report(engine)
    assert data["last_compaction"]["output_tokens"] == 19
    assert "PRIVATE" not in json.dumps(data)
