"""Change the underlying file while a handoff call is in flight."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pico.context_engine import ContextEngine
from pico.context_evidence import signature


def scenario(
    root, mode="ok", refresh=False, recent=False, changed=True, already_stale=False
):
    path = root / "config.txt"
    path.write_text("ORIGINAL_347", encoding="utf8")
    read = Mock(
        side_effect=lambda args: (root / args["path"]).read_text(encoding="utf8")
    )

    def complete(prompt, limit):
        if changed:
            path.write_text("CURRENT_619", encoding="utf8")
        if mode == "invalid":
            return "bad JSON"
        if mode == "timeout":
            raise TimeoutError()
        return json.dumps(
            {
                "goal": [{"text": "check config", "refs": [0]}],
                "next": [
                    {
                        "text": "verify" if recent or already_stale else "ORIGINAL_347",
                        "refs": [0 if recent else 1],
                    }
                ],
            }
        )

    agent = SimpleNamespace(
        session={"history": []},
        max_new_tokens=512,
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        model_client=SimpleNamespace(complete=Mock(side_effect=complete)),
        session_store=Mock(),
        current_task_state=None,
        redact_text=str,
        root=root,
        path=lambda name: root / name,
        validate_tool=Mock(),
        tools={"read_file": {"risky": False, "run": read}},
    )
    engine = ContextEngine(agent, 8192, refresh_reads=refresh)
    engine.history.append({"role": "user", "content": "inspect config"})
    event = {
        "role": "tool",
        "name": "read_file",
        "args": {"path": "config.txt"},
        "content": "ORIGINAL_347",
        "evidence": {
            "path": "config.txt",
            "digest": signature(agent, "config.txt"),
            "body": "ORIGINAL_347",
        },
    }
    if not recent:
        engine.history.append(event)
    for i in range(6):
        engine.history.append(
            {"role": "tool", "name": "search", "content": str(i) + "x" * 1100}
        )
    if recent:
        engine.history.append(event)
    if already_stale:
        path.write_text("INTERMEDIATE_523", encoding="utf8")
    return engine, read


@pytest.mark.parametrize("mode", ["ok", "invalid", "timeout"])
@pytest.mark.parametrize("recent", [False, True])
@pytest.mark.parametrize("refresh", [False, True])
def test_change_during_handoff(tmp_path, mode, recent, refresh):
    engine, read = scenario(tmp_path, mode, refresh, recent)
    prompt, meta = engine.build("inspect config", auto=True)
    assert "ORIGINAL_347" not in prompt
    assert ("CURRENT_619" in prompt) == refresh
    assert meta["compaction"]["status"] == "fallback"
    assert meta["input_estimate"] <= meta["input_limit"]
    assert engine.state["cursor"] == 0
    engine.agent.session_store.save.assert_not_called()
    engine.agent.model_client.complete.assert_called_once()
    assert read.call_count == int(refresh)


def test_already_refreshed_data_cannot_survive_another_change(tmp_path):
    engine, read = scenario(tmp_path, refresh=True, already_stale=True)
    prompt, meta = engine.build("inspect config", auto=True)
    assert "INTERMEDIATE_523" not in prompt and "CURRENT_619" in prompt
    assert read.call_count <= 2 and meta["refreshed_events"] == [1]


def test_unchanged_file_still_commits(tmp_path):
    engine, read = scenario(tmp_path, refresh=True, changed=False)
    prompt, meta = engine.build("inspect config", auto=True)
    assert meta["compaction"]["status"] == "ok" and engine.state["cursor"] > 1
    assert "ORIGINAL_347" in prompt
    read.assert_not_called()


def test_manual_change_cannot_commit(tmp_path):
    engine, _ = scenario(tmp_path)
    result = engine.compact()
    assert result["status"] == "fallback"
    assert engine.state["cursor"] == 0


def test_rebuild_shares_two_refresh_slots(tmp_path):
    engine, read = scenario(tmp_path, refresh=True, already_stale=True)
    (tmp_path / "extra.txt").write_text("SECOND", encoding="utf8")
    engine.history.append(
        {
            "role": "tool",
            "name": "read_file",
            "args": {"path": "extra.txt"},
            "content": "prior",
            "evidence": {"path": "extra.txt", "digest": "old", "body": "prior"},
        }
    )
    prompt, meta = engine.build("inspect config", auto=True)
    assert read.call_count == 2 and meta["refreshed_events"] == []
    assert "INTERMEDIATE_523" not in prompt and "ORIGINAL_347" not in prompt
    assert meta["compaction"]["evidence_changed"]


def test_agent_sees_updated_file_on_next_action(tmp_path):
    from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext
    from pico.compactor import INSTRUCTIONS

    path = tmp_path / "config.txt"
    path.write_text("ORIGINAL_347", encoding="utf8")
    for n in (1, 2):
        (tmp_path / f"log{n}.txt").write_text("unrelated " * 500, encoding="utf8")

    class Client(FakeModelClient):
        def complete(self, prompt, max_new_tokens, **kwargs):
            if prompt.startswith(INSTRUCTIONS):
                assert "ORIGINAL_347" in prompt
                path.write_text("CURRENT_619", encoding="utf8")
                return json.dumps(
                    {
                        "goal": [{"text": "inspect config", "refs": [0]}],
                        "next": [{"text": "ORIGINAL_347", "refs": [1]}],
                    }
                )
            return super().complete(prompt, max_new_tokens, **kwargs)

    actions = [
        "<tool>" + json.dumps({"name": "read_file", "args": {"path": name}}) + "</tool>"
        for name in ("config.txt", "log1.txt", "log2.txt")
    ]
    client = Client([*actions, "<final>done</final>"])
    agent = Pico(
        client,
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico/sessions"),
        approval_policy="auto",
    )
    engine = agent.configure_context(14000, refresh_reads=True)
    assert agent.ask("inspect config") == "done"
    assert engine.state["cursor"] == 0 and engine.attempt["evidence_changed"]
    assert "CURRENT_619" in client.prompts[-1]
    assert "ORIGINAL_347" not in client.prompts[-1]
