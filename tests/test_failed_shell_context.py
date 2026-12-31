"""Run a real failing process through Pico before exercising both evidence paths."""

import os

import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext
from pico.log_focus import historical_diagnostics


@pytest.fixture(params=[False, True], ids=["error", "partial"])
def failed_command(tmp_path, request):
    text = "ERROR cache_limit expected 121"
    padding = "".join(f"job {i} healthy\n" for i in range(300))
    (tmp_path / "report.txt").write_text(
        padding + text + "\n" + padding, encoding="utf8"
    )
    agent = Pico(
        FakeModelClient([]),
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico" / "sessions"),
        approval_policy="auto",
    )
    engine = agent.configure_context(16384)
    windows = os.name == "nt"
    parts = ["type report.txt" if windows else "cat report.txt"]
    if request.param:
        parts.append("echo updated > marker.txt")
    parts.append("exit 1")
    args = {"command": (" & " if windows else "; ").join(parts)}
    content = agent.run_tool("run_shell", args)
    status = agent._last_tool_result_metadata["tool_status"]
    assert status == ("partial_success" if request.param else "error")
    assert content.startswith("exit_code: 1\n") and text not in content
    agent.record(
        {
            "role": "tool",
            "name": "run_shell",
            "args": args,
            "content": content,
            "tool_status": status,
        }
    )
    assert text in engine.history[0]["evidence"]["body"]
    return engine, text


def test_nonzero_reselect(failed_command):
    engine, text = failed_command
    assert text in engine.events("cache_limit")[0][1]


def test_nonzero_history(failed_command):
    engine, text = failed_command
    events = engine.events("cache_limit")
    rows = historical_diagnostics(events, engine.history, "cache_limit", [])
    assert rows and rows[0][1].strip() == text


def test_changed_workspace_still_invalidates(failed_command, tmp_path):
    engine, text = failed_command
    (tmp_path / "other.txt").write_text("changed")
    assert text not in engine.build("cache_limit")[0]
    assert "stale" in engine.events("cache_limit")[0][1]


@pytest.mark.parametrize(
    "guard", ["rejected", "missing", "exception", "edited", "zero"]
)
def test_nonprocess_errors_cannot_supply_history(guard):
    from pico.log_focus import recorded_shell_output

    body = "exit_code: 1\nERROR cache_limit"
    if guard == "exception":
        body = "error: tool run_shell failed: launch failed"
    if guard == "zero":
        body = "exit_code: 0\nERROR cache_limit"
    event = {
        "role": "tool",
        "name": "run_shell",
        "tool_status": "error",
        "content": body,
        "evidence": {"digest": "snapshot", "path": None, "body": body},
    }
    if guard == "edited":
        event["content"] += " edited"
    if guard == "missing":
        del event["evidence"]
    if guard == "rejected":
        event["tool_status"] = "rejected"
    assert not recorded_shell_output(event)
