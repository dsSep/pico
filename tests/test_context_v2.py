import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext


def make(root, outputs=(), window=16384, **kwargs):
    (root / "README.md").write_text("demo", encoding="utf8")
    agent = Pico(FakeModelClient(outputs), WorkspaceContext.build(root),
                 SessionStore(root / ".pico" / "sessions"), approval_policy="auto", **kwargs)
    agent.configure_context(window)
    return agent


def test_history_can_use_spare_budget_without_losing_rules(tmp_path):
    agent = make(tmp_path)
    rule = "Keep API v1. Never change schema."
    agent.record({"role": "user", "content": rule})
    for i in range(2):
        agent.record({"role": "tool", "name": "run_shell", "args": {"command": "pytest"},
                      "content": str(i) + "x" * 2549})
    prompt, meta = agent._build_prompt_and_metadata("Continue")
    assert rule in prompt
    assert meta["input_estimate"] <= meta["input_limit"]
    assert prompt.endswith("Continue")


def test_oversize_user_input_stops_before_inference(tmp_path):
    agent = make(tmp_path)
    with pytest.raises(RuntimeError, match="context"):
        agent.ask("中文" * 20000)
    assert not agent.model_client.prompts


def summary(ref=0):
    import json
    return json.dumps({"goal": [{"text": "Repair API", "refs": [ref]}],
                       "next": [{"text": "Check tests", "refs": [ref]}],
                       "decisions": [], "completed": [], "blockers": [], "excluded": []})


def fill(agent):
    agent.record({"role": "user", "content": "Never change schema."})
    for i in range(12):
        agent.record({"role": "tool", "name": "run_shell", "args": {"command": "pytest"},
                      "content": f"step-{i} " + "x"*2500 + " FAIL_END"})


def test_auto_compact_resume_and_reset(tmp_path):
    agent = make(tmp_path, [summary(), "<final>done</final>"])
    fill(agent)
    assert agent.ask("Continue") == "done"
    assert len(agent.model_client.prompts) == 2
    prompt = agent.model_client.prompts[-1]
    assert "Check tests" in prompt and "Never change schema." in prompt
    assert "step-11 " in prompt and "step-0 " not in prompt
    assert len(agent.session["history"]) == 15
    resumed = Pico.from_session(FakeModelClient([]), agent.workspace, agent.session_store, agent.session["id"])
    engine = resumed.configure_context(16384)
    assert engine.state["cursor"] > 0
    assert "Check tests" in resumed.prompt("Continue")
    resumed.reset()
    assert "Check tests" not in resumed.prompt("New task")


@pytest.mark.parametrize("bad", ["not json", summary(999), "{}"])
def test_bad_handoff_falls_back_without_moving_cursor(tmp_path, bad):
    agent = make(tmp_path, [bad, "<final>done</final>"])
    fill(agent)
    assert agent.ask("Continue") == "done"
    assert agent.context_engine.state["cursor"] == 0
    assert agent.last_prompt_metadata["compaction"]["status"] == "fallback"
    assert "Never change schema." in agent.model_client.prompts[-1]
    agent.prompt("Continue")
    assert len(agent.model_client.prompts) == 2


def test_manual_incremental_handoff_keeps_source_events(tmp_path):
    agent = make(tmp_path, [summary(), summary()])
    engine = agent.context_engine
    for i in range(2):
        agent.record({"role": "user", "content": "Investigate " + str(i)*900})
        assert engine.compact("preserve tests")["status"] == "ok"
    assert engine.state["cursor"] == 2
    assert "preserve tests" in agent.model_client.prompts[-1]
    assert "0000000000" not in agent.model_client.prompts[-1]
    assert "Repair API" in agent.model_client.prompts[-1]
