import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext


def make(root, outputs=(), window=16384, **kwargs):
    (root / "README.md").write_text("demo", encoding="utf8")
    agent = Pico(
        FakeModelClient(outputs),
        WorkspaceContext.build(root),
        SessionStore(root / ".pico" / "sessions"),
        approval_policy="auto",
        **kwargs,
    )
    agent.configure_context(window)
    return agent


def test_history_can_use_spare_budget_without_losing_rules(tmp_path):
    agent = make(tmp_path)
    rule = "Keep API v1. Never change schema."
    agent.record({"role": "user", "content": rule})
    for i in range(2):
        agent.record(
            {
                "role": "tool",
                "name": "run_shell",
                "args": {"command": "pytest"},
                "content": str(i) + "x" * 2549,
            }
        )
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

    return json.dumps(
        {
            "goal": [{"text": "Repair API", "refs": [ref]}],
            "next": [{"text": "Check tests", "refs": [ref]}],
            "decisions": [],
            "completed": [],
            "blockers": [],
            "excluded": [],
        }
    )


def fill(agent):
    agent.record({"role": "user", "content": "Never change schema."})
    for i in range(12):
        agent.record(
            {
                "role": "tool",
                "name": "run_shell",
                "args": {"command": "pytest"},
                "content": f"step-{i} " + "x" * 2500 + " FAIL_END",
            }
        )


def test_auto_compact_resume_and_reset(tmp_path):
    agent = make(tmp_path, [summary(), "<final>done</final>"])
    fill(agent)
    assert agent.ask("Continue") == "done"
    assert len(agent.model_client.prompts) == 2
    prompt = agent.model_client.prompts[-1]
    assert "Check tests" in prompt and "Never change schema." in prompt
    assert "step-11 " in prompt and "step-0 " not in prompt
    assert len(agent.session["history"]) == 15
    resumed = Pico.from_session(
        FakeModelClient([]), agent.workspace, agent.session_store, agent.session["id"]
    )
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
        agent.record({"role": "user", "content": "Investigate " + str(i) * 900})
        assert engine.compact("preserve tests")["status"] == "ok"
    assert engine.state["cursor"] == 2
    assert "preserve tests" in agent.model_client.prompts[-1]
    assert "0000000000" not in agent.model_client.prompts[-1]
    assert "Repair API" in agent.model_client.prompts[-1]


def test_stale_evidence_invalidates_handoff_and_recovery(tmp_path):
    agent = make(tmp_path, [summary()])
    path = tmp_path / "auth.py"
    path.write_text("x" * 5000 + "FAIL_END")
    args = {"path": "auth.py"}
    output = agent.run_tool("read_file", args)
    agent.record({"role": "tool", "name": "read_file", "args": args, "content": output})
    assert "FAIL_END" in output
    assert "FAIL_END" in agent.run_tool("recover_context", {"event": 0, "offset": 3000})
    assert agent.context_engine.compact()["status"] == "ok"
    path.write_text("new")
    prompt = agent.prompt("continue")
    assert "Stale evidence" in prompt and "Check tests" not in prompt
    assert "Stale evidence" in agent.run_tool("recover_context", {"event": 0})


def test_shell_tail_redacted_and_invalidated(tmp_path, monkeypatch):
    monkeypatch.setenv("PICO_TEST_SECRET", "hidden-123456")
    agent = make(tmp_path, secret_env_names=["PICO_TEST_SECRET"])
    agent.tools["run_shell"]["run"] = lambda args: (
        "exit_code: 1 " + "x" * 6000 + "hidden-123456 FAIL_END"
    )
    args = {"command": "pytest"}
    output = agent.run_tool("run_shell", args)
    agent.record({"role": "tool", "name": "run_shell", "args": args, "content": output})
    assert "hidden-123456" not in str(agent.session["history"])
    assert "FAIL_END" in agent.prompt("continue")
    (tmp_path / "change.py").write_text("changed")
    assert "[0 stale]" in agent.prompt("continue")


def test_commands_are_local_except_compact(tmp_path):
    from pico import build_arg_parser

    assert (
        build_arg_parser().parse_args(["--context-window", "16384"]).context_window
        == 16384
    )
    agent = make(tmp_path)
    engine = agent.context_engine
    fill(agent)
    assert "input_estimate" in engine.command("/context")
    engine.command("/pin", "Keep it short")
    assert "Keep it short" in engine.command("/rules")
    assert "Never change schema." not in engine.command(
        "/unpin", "Never change schema."
    )
    assert "FAIL_END" in engine.command("/history", "fail_end")
    assert not agent.model_client.prompts


def test_token_counter_and_no_duplicate_current_message(tmp_path):
    agent = make(tmp_path)
    engine = agent.configure_context(8192, counter=lambda s: len(s) // 2)
    msg = "Never change table abc."
    agent.record({"role": "user", "content": msg})
    agent.record(
        {"role": "tool", "name": "read_file", "args": {}, "content": "x" * 5000}
    )
    prompt, meta = engine.build(msg)
    assert prompt.count(msg) == 1
    assert meta["input_estimate"] == len(prompt) // 2


def test_failed_persistence_does_not_commit(tmp_path, monkeypatch):
    agent = make(tmp_path, [summary()])
    engine = agent.context_engine
    agent.record({"role": "user", "content": "x" * 800})

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(agent.session_store, "save", fail)
    with pytest.raises(OSError):
        engine.compact()
    assert engine.state["cursor"] == 0
    assert not engine.summary()


def test_timeout_stops_retrying(tmp_path):
    agent = make(tmp_path)
    fill(agent)
    engine = agent.context_engine
    for _ in range(3):
        prompt, meta = engine.build("Continue", auto=True)
        assert "Never change schema." in prompt
        assert meta["input_estimate"] <= meta["input_limit"]
    assert len(agent.model_client.prompts) == 1


def test_stale_episodic_copy_cannot_restore_old_file(tmp_path):
    agent = make(tmp_path)
    path = tmp_path / "auth.py"
    path.write_text("OBSOLETE_AUTH_LOGIC")
    args = {"path": "auth.py"}
    text = agent.run_tool("read_file", args)
    agent.record({"role": "tool", "name": "read_file", "args": args, "content": text})
    path.write_text("replacement")
    assert "OBSOLETE_AUTH_LOGIC" not in agent.prompt("check auth.py")


def test_legacy_mode_never_spends_extra_request(tmp_path):
    agent = make(tmp_path, ["<final>ok</final>"])
    fill(agent)
    agent.context_engine = None
    assert agent.ask("Continue") == "ok"
    assert len(agent.model_client.prompts) == 1
