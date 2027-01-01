import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pico import FakeModelClient
from pico.compactor import FIELDS
from pico.context_engine import ContextEngine


def replay(
    text,
    section="decisions",
    *,
    role="user",
    correction=None,
    rounds=5,
    wording=None,
    replacement=None,
    padding="",
    adaptive=True,
):
    recorded = {"role": role, "content": text}
    first = {key: [] for key in FIELDS}
    first["goal"] = [{"text": "configure service", "refs": [0]}]
    first["next"] = [{"text": "verify", "refs": [0]}]
    first[section] = [{"text": wording or text, "refs": [1]}]
    outputs = [json.dumps(first)]
    history = [{"role": "user", "content": "configure service"}, recorded]
    for turn in range(1, rounds):
        source = 2 + turn + int(bool(correction))
        later = {key: [] for key in FIELDS}
        later["goal"] = first["goal"]
        later["next"] = [{"text": "verify" + padding, "refs": [source]}]
        if replacement:
            later[section] = [{"text": replacement, "refs": [1]}]
        outputs.append(json.dumps(later))
    agent = SimpleNamespace(
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        session={"history": history},
        session_store=Mock(),
        max_new_tokens=512,
        model_client=FakeModelClient(outputs),
        redact_text=str,
        current_task_state=None,
    )
    engine = ContextEngine(agent, 4096, adaptive_handoff=adaptive)
    snapshots = []
    for turn in range(rounds):
        if turn == 1 and correction:
            history.append({"role": "user", "content": correction})
        history.append({"role": "tool", "name": "run_shell", "content": "log" * 350})
        result = engine.compact()
        assert result["status"] == "ok" and result["cursor"] == len(history)
        snapshots.append((engine.summary(), result))
    assert len(agent.model_client.prompts) == rounds
    assert agent.session_store.save.call_count == rounds
    return engine, snapshots


@pytest.mark.parametrize(
    "text", ["timeout=347 ms", "批量大小选 121", "Use schema v1.4"]
)
@pytest.mark.parametrize("section", ["decisions", "excluded"])
def test_survives_repeated_omission(text, section):
    engine, snapshots = replay(text, section)
    assert [bool(data[section]) for data, _ in snapshots] == [True] * 5
    for data, result in snapshots[1:]:
        assert data[section] == [{"text": text, "refs": [1]}]
        assert result["carried_facts"] == 1
    assert text in engine.build("continue")[0]


@pytest.mark.parametrize(
    "change",
    [
        {"role": "tool"},
        {"role": "assistant"},
        # Conflicting literals now fail before commit. Exercise a non-verbatim
        # but equivalent assignment here to keep testing later omission.
        {"wording": "timeout = 347"},
        {"correction": "change timeout to 999"},
        {"replacement": "new decision"},
        {"section": "completed"},
        {"adaptive": False},
    ],
)
def test_no_unjustified_restore(change):
    engine, _ = replay("timeout=347", rounds=2, **change)
    assert "347" not in engine.summary_text()


def test_budget_prefers_valid_new_summary_over_optional_decision():
    engine, snapshots = replay("timeout=347" + "a" * 160, rounds=2, padding="b" * 500)
    data, attempt = snapshots[-1]
    assert not data["decisions"] and attempt["carried_facts"] == 0
    assert attempt["summary_size"] <= attempt["summary_limit"]
    assert engine.state["cursor"] == 4


@pytest.mark.parametrize("saved", [0, 1, 2])
def test_automatic_handoff_after_resume(saved):
    old, _ = replay("timeout=347", rounds=1)
    agent = old.agent
    agent.session = agent.session_store.save.call_args.args[0]
    engine = ContextEngine(agent, 4096)
    for i in range(3):
        engine.history.append(
            {"role": "tool", "name": "run_shell", "content": str(i) + "z" * 1050}
        )
    agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [{"text": "configure service", "refs": [0]}],
                    "next": [{"text": "check result", "refs": [3]}],
                }
            )
        ]
    )
    for _ in range(saved):
        engine.history.append({"role": "user", "content": "continue"})
    prompt, meta = engine.build("continue", auto=True)
    assert meta["compaction"]["status"] == "ok"
    assert meta["compaction"]["carried_facts"] == 1
    assert engine.state["cursor"] == 4 and prompt.count("timeout=347") == 1
    assert meta["input_estimate"] <= meta["input_limit"]
    assert len(agent.model_client.prompts) == 1


@pytest.mark.parametrize("section", ["decisions", "excluded"])
@pytest.mark.parametrize(
    "message", ["继续", " 请继续。 ", "continue", "Please proceed!"]
)
def test_continuation_preserves_user_fact(section, message):
    engine, snapshots = replay("timeout=347 ms", section, correction=message)
    assert all(
        data[section] == [{"text": "timeout=347 ms", "refs": [1]}]
        for data, _ in snapshots
    )
    assert engine.build("continue")[0].count("timeout=347 ms") == 1


@pytest.mark.parametrize(
    "message", ["继续，但改成 999", "continue with timeout=999", "proceed?"]
)
def test_not_a_pure_continuation(message):
    engine, _ = replay("timeout=347 ms", correction=message)
    assert "347" not in engine.summary_text()


def test_saved_continuations_do_not_hide_a_correction():
    engine, _ = replay("timeout=347 ms", rounds=1)
    for text in ["change timeout to 999", "continue", "继续"]:
        engine.history.append({"role": "user", "content": text})
    engine.history.append({"role": "tool", "name": "search", "content": "z" * 1000})
    engine.agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [{"text": "configure service", "refs": [0]}],
                    "next": [{"text": "verify", "refs": [6]}],
                }
            )
        ]
    )
    assert engine.compact()["status"] == "ok"
    assert "347" not in engine.summary_text()
