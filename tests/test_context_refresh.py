import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext


def make(tmp_path):
    agent = Pico(
        FakeModelClient([]),
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico/sessions"),
        allowed_tools=["read_file"],
    )
    agent.configure_context(16000, refresh_reads=True)
    return agent


def previous(agent, path):
    args = {"path": path.name, "start": 2, "end": 2}
    path.write_text("first\nold value")
    agent.record(
        {
            "role": "tool",
            "name": "read_file",
            "args": args,
            "content": agent.run_tool("read_file", args),
        }
    )
    path.write_text("do not include line one\nnew value")


def test_refresh_range_and_budget(tmp_path):
    agent = make(tmp_path)
    for i in range(3):
        previous(agent, tmp_path / f"file{i}.txt")
    prompt, meta = agent.context_engine.build("continue", auto=True)
    assert meta["refreshed_events"] == [2, 1]
    assert "new value" in prompt and "old value" not in prompt
    assert "do not include line one" not in prompt
    assert meta["input_estimate"] <= meta["input_limit"]
    assert agent.context_engine.build("continue")[1]["refreshed_events"] == []


@pytest.mark.parametrize(
    "reason", ["large", "missing", "blocked", "unavailable", "disabled"]
)
def test_refresh_limits(tmp_path, reason):
    agent = make(tmp_path)
    path = tmp_path / "file.txt"
    previous(agent, path)
    if reason == "large":
        path.write_text("x" * 65537)
    elif reason == "missing":
        path.unlink()
    elif reason == "blocked":

        def deny(*args):
            raise ValueError("blocked")

        agent.validate_tool = deny
    elif reason == "unavailable":
        agent.tools.pop("read_file")
    else:
        agent.context_engine.refresh_reads = False
    prompt, meta = agent.context_engine.build("continue", auto=True)
    assert meta["refreshed_events"] == []
    assert "old value" not in prompt


def test_fold_only_exact_repetitions():
    from pico.context_engine import fold_log

    line = "service healthy for tenant 03\n"
    assert (
        fold_log(line * 40 + "error 901")
        == "[identical lines x40] " + line + "error 901"
    )
    phrase = "healthy on node 9. "
    assert fold_log(phrase * 16 + "FAIL") == "[repeated 16x] " + phrase + "FAIL"
    unique = "".join(f"node {n} healthy\n" for n in range(100))
    assert fold_log(unique) == unique


def test_fold_before_summary_never_mutates_source(tmp_path):
    agent = make(tmp_path)
    body = "repeat this status line\n" * 120 + "FAIL_END"
    for i in range(6):
        agent.record(
            {
                "role": "tool",
                "name": "run_shell",
                "content": body,
                "args": {"command": "pytest"},
            }
        )
    prompt, meta = agent.context_engine.build("continue", auto=True)
    assert "FAIL_END" in prompt and meta["folded_tokens"] > 0
    assert agent.session["history"][0]["content"] == body
    assert not agent.model_client.prompts


@pytest.mark.parametrize("refs", [[0], [1], [0, 1]])
def test_refresh_after_recovery_checkpoint(tmp_path, refs):
    agent = make(tmp_path)
    engine = agent.context_engine
    path = tmp_path / "file.txt"
    previous(agent, path)
    path.write_text("first\nold value")
    args = {"event": 0}
    recovered = engine.evidence.recover(args)
    assert "old value" in recovered
    agent.record(
        {"role": "tool", "name": "recover_context", "args": args, "content": recovered}
    )
    with pytest.raises(ValueError, match="invalid evidence"):
        engine.evidence.recover({"event": 1})
    engine.state.update(
        cursor=2, summary={"goal": [{"text": "old value", "refs": refs}]}
    )
    path.write_text("private first line\nnew value")
    prompt, meta = engine.build("continue", auto=True)
    assert "old value" not in prompt and "private first line" not in prompt
    assert meta["refreshed_events"] == [0] and prompt.count("new value") == 1
    agent.tools.pop("read_file")
    blocked, meta = engine.build("continue", auto=True)
    assert not meta["refreshed_events"]
    assert "new value" not in blocked and "old value" not in blocked
    assert not agent.model_client.prompts
