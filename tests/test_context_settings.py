"""Force repeated omissions to isolate what the runtime preserves."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pico import FakeModelClient
from pico.context_engine import ContextEngine

VALUES = ["database=sqlite", "timeout=347 ms", "api.version=v2", "batch_size=121"]


def fact(index, text):
    return {"refs": [index], "text": text}


def checkpoint(values=VALUES):
    history = [{"role": "user", "content": "set service options"}]
    history.extend({"role": "user", "content": v} for v in values)
    history.append({"role": "tool", "name": "search", "content": "x" * 1100})
    agent = SimpleNamespace(
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        session={"history": history},
        session_store=Mock(),
        max_new_tokens=512,
        redact_text=str,
        current_task_state=None,
    )
    engine = ContextEngine(agent, 4096)
    save(engine, [fact(i, v) for i, v in enumerate(values, 1)])
    return engine


def save(engine, decisions=(), padding=""):
    result = {
        "goal": [fact(0, "configure")],
        "next": [fact(len(engine.history) - 1, "test" + padding)],
        "decisions": list(decisions),
    }
    engine.agent.model_client = FakeModelClient([json.dumps(result)])
    attempt = engine.compact()
    assert attempt["status"] == "ok" and attempt["cursor"] == len(engine.history)
    assert len(engine.agent.model_client.prompts) == 1
    return attempt


def update(engine, *messages, decisions=(), padding=""):
    engine.history.extend({"role": "user", "content": text} for text in messages)
    engine.history.append({"role": "tool", "name": "search", "content": "log" * 350})
    return save(engine, decisions, padding)


@pytest.mark.parametrize("rounds", [2, 3, 4, 5])
def test_multiple_settings_survive_omission_and_resume(rounds):
    engine = checkpoint()
    for _ in range(rounds - 1):
        result = update(engine, "继续")
        engine.agent.session = json.loads(
            json.dumps(engine.agent.session_store.save.call_args.args[0])
        )
        engine = ContextEngine(engine.agent, 4096)
    assert result["carried_facts"] == 4
    assert sorted(
        (f["refs"][0], f["text"]) for f in engine.summary()["decisions"]
    ) == list(enumerate(VALUES, 1))
    prompt, meta = engine.build("continue")
    assert all(prompt.count(v) == 1 for v in VALUES)
    assert meta["input_estimate"] <= meta["input_limit"]


def test_new_value_shadows_only_its_own_key():
    engine = checkpoint()
    attempt = update(engine, "timeout=999 ms", decisions=[fact(6, "timeout=999 ms")])
    prompt = engine.build("continue")[0]
    assert attempt["carried_facts"] == 3
    assert "347" not in prompt and "999" in prompt
    assert all(v in prompt for v in VALUES if not v.startswith("timeout"))


@pytest.mark.parametrize(
    "message",
    [
        "reset all settings",
        "timeout=999 and reset everything",
        "timeout=999\ndatabase=mysql",
    ],
)
def test_ambiguous_change_stops_automatic_carry(message):
    engine = checkpoint()
    assert update(engine, message)["carried_facts"] == 0


def test_ignore_duplicate_and_replaced_sources():
    engine = checkpoint()
    engine.state["ignored"] = [VALUES[0]]
    engine.state["summary"]["excluded"] = [fact(2, VALUES[1])]
    attempt = update(engine, decisions=[fact(4, "new wording")])
    assert attempt["carried_facts"] == 1
    assert engine.summary()["decisions"] == [fact(4, "new wording"), fact(3, VALUES[2])]


def test_newest_first_in_tight_window():
    engine = checkpoint()
    result = update(engine, padding="x" * 530)
    assert 0 < result["carried_facts"] < 4
    assert engine.summary()["decisions"][0] == fact(4, VALUES[3])
    assert result["summary_size"] <= result["summary_limit"]


def test_settings_are_case_sensitive_and_allow_horizontal_whitespace():
    values = ["PORT=443", "port = 8080", "timeout\t=\t25 ms"]
    engine = checkpoint(values)
    assert update(engine)["carried_facts"] == 3
    assert engine.setting_key("host=two words") is None
    assert engine.setting_key("key=123 tms") is None


def test_change_hides_stale_value_before_next_compaction():
    engine = checkpoint()
    stored = json.dumps(engine.state["summary"])
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    prompt, _ = engine.build("timeout=999 ms")
    assert "timeout=347 ms" not in prompt
    assert prompt.count("timeout=999 ms") == 1
    assert all(v in prompt for v in VALUES if "timeout" not in v)
    assert json.dumps(engine.state["summary"]) == stored


def test_model_repeating_old_value_cannot_commit_it_again():
    # Both assignments must be in the payload for both references to be valid.
    engine = checkpoint([*VALUES, "timeout=999 ms"])
    result = engine.attempt
    assert result["status"] == "ok"
    assert "347" not in json.dumps(engine.state["summary"])
    assert "999" in engine.build("continue")[0]
    assert result["superseded_facts"] == 1
    assert result["summary_size"] == engine.budget.count(
        json.dumps(engine.state["summary"], ensure_ascii=False, separators=(",", ":"))
    )


def test_old_value_does_not_reappear_on_failed_summary():
    engine = checkpoint()
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    engine.agent.model_client = FakeModelClient(["{}"])
    cursor = engine.state["cursor"]
    assert engine.compact()["status"] == "fallback"
    assert engine.state["cursor"] == cursor
    assert "347" not in engine.build("continue")[0]
    assert "347" not in engine.agent.model_client.prompts[0]


def test_tool_output_cannot_cancel_a_user_setting():
    engine = checkpoint()
    engine.history.append(
        {"role": "tool", "name": "search", "content": "timeout=999 ms"}
    )
    assert "347" in engine.summary_text()


def test_hidden_reference_cannot_be_reused_by_the_model():
    engine = checkpoint()
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    engine.history.append({"role": "tool", "name": "search", "content": "log" * 350})
    engine.agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [fact(0, "configure")],
                    "next": [fact(7, "test")],
                    "decisions": [fact(2, VALUES[1]), fact(6, "timeout=999 ms")],
                }
            )
        ]
    )
    result = engine.compact()
    assert (result["status"], result["reason"]) == ("fallback", "unknown reference")
    assert "347" not in engine.build("continue")[0]


def test_only_literal_user_decisions_are_filtered():
    engine = checkpoint()
    engine.state["summary"]["decisions"].append(fact(5, "timeout=from-tool"))
    engine.state["summary"]["excluded"] = [fact(2, VALUES[1])]
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    data = engine.summary()
    assert fact(2, VALUES[1]) not in data["decisions"]
    assert fact(5, "timeout=from-tool") in data["decisions"]
    assert data["excluded"] == [fact(2, VALUES[1])]
