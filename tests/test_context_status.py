"""Local status must not run the prompt builder or expose message contents."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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


def test_reasons_distinguish_threshold_tail_and_cooldown():
    engine = engine_with_history()
    assert engine.build("look")[1]["decision"] == "preview"
    assert engine.build("look", auto=True)[1]["decision"] == "below_threshold"
    engine.history.append({"role": "tool", "name": "search", "content": "x" * 3000})
    assert engine.build("look", auto=True)[1]["decision"] == "protected_tail"
    fill(engine)
    _, meta = engine.build("inspect", auto=True)
    assert meta["decision"] == "pressure" and meta["pressure"] >= meta["threshold"]
    assert meta["compaction"]["trigger_pressure"] == meta["pressure"]
    assert meta["compaction"]["status"] == "fallback"
    _, again = engine.build("inspect", auto=True)
    assert again["decision"] == "cooldown" and again["cooldown_events"] == 4
    assert (
        again["compaction"] is None
        and report(engine)["last_compaction"] == meta["compaction"]
    )
    assert len(engine.agent.model_client.prompts) == 1


@pytest.mark.parametrize("outcome", ["ok", "fallback", "error"])
def test_trace_ranges_and_persistence(outcome):
    reply = json.dumps(
        {
            "goal": [{"text": "USER_PRIVATE", "refs": [0]}],
            "next": [{"text": "check", "refs": [1]}],
        }
    )
    engine = engine_with_history("{}" if outcome == "fallback" else reply)
    fill(engine)
    engine.agent.current_task_state = object()
    engine.agent.emit_trace = Mock()
    if outcome == "error":
        engine.agent.session_store.save.side_effect = OSError("PATH_PRIVATE")
        with pytest.raises(OSError):
            engine.build("inspect", auto=True)
    else:
        engine.build("inspect", auto=True)
    started, finished = engine.agent.emit_trace.call_args_list
    assert (
        started.args[1] == "compaction_started"
        and finished.args[1] == "compaction_finished"
    )
    start, end = started.args[-1], finished.args[-1]
    assert start["trigger"] == "pressure" and start["trigger_pressure"] >= 0.8
    assert (
        start["sent_until"] is None
        and 1 < end["sent_until"] <= start["eligible_events"]
    )
    assert end["committed_events"] == (end["sent_until"] if outcome == "ok" else 0)
    assert (
        end["status"] == outcome and end["committed_events"] == engine.state["cursor"]
    )
    assert end == report(engine)["last_compaction"] and "PRIVATE" not in json.dumps(end)
    if outcome == "error":
        assert end["reason"] == "checkpoint_write_failed"


def test_event_ids_reconstruct_the_window_without_logging_content():
    engine = engine_with_history()
    fill(engine)
    engine.history.insert(5, {"role": "user", "content": "inspect"})
    prompt, meta = engine.build("inspect")
    selection = meta["event_selection"]
    assert selection["request_event"] == 5
    ids = set(range(selection["recent_start"], selection["history_end"])) - {5}
    assert len(ids) == selection["recent_count"]
    assert selection["candidates"] == len(ids) + meta["dropped_events"] + len(
        meta["diagnostic_events"]
    )
    assert all(f"[{i} search]" in prompt for i in ids)
    assert "PRIVATE" not in json.dumps(report(engine))


def test_manual_no_room_never_reports_sent_events():
    engine = engine_with_history()
    engine.budget.limit = 1800
    engine.history.append({"role": "tool", "name": "search", "content": "x" * 3800})
    result = engine.compact()
    assert result["reason"] == "no room"
    assert result["trigger"] == "manual" and result["sent_until"] is None
    assert not engine.agent.model_client.prompts


def test_manual_retry_fits_one_tool_and_stops_at_its_id():
    engine = engine_with_history()
    engine.history.extend(
        [
            {"role": "tool", "name": "search", "content": "start" + "x" * 3800 + "end"},
            {"role": "user", "content": "later"},
        ]
    )
    result = engine.compact()
    assert result["sent_until"] == 1
    (prompt,) = engine.agent.model_client.prompts
    assert "start" in prompt and "end" in prompt and "[omitted]" in prompt
    assert "later" not in prompt and prompt.endswith("Allowed refs: [0]")
    engine.budget.check(prompt)
    assert engine.state["cursor"] == 0  # The fake reply is invalid.


def test_manual_retry_never_shortens_user_instructions_to_fit():
    engine = engine_with_history()
    engine.history.append({"role": "user", "content": "x" * 3800})
    assert engine.compact()["reason"] == "no room"
    assert not engine.agent.model_client.prompts
