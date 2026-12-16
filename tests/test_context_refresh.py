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
