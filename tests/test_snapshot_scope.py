from unittest.mock import Mock

import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext


@pytest.mark.parametrize(
    "outcome", ["empty", "unchanged", "change", "failed", "partial"]
)
def test_shell_snapshot_scope(tmp_path, outcome):
    agent = Pico(
        FakeModelClient([]),
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico" / "sessions"),
        approval_policy="auto",
    )
    engine = agent.configure_context(16384)
    file = tmp_path / "source.txt"
    if outcome != "empty":
        file.write_text("original")

    def command(args):
        if outcome in ("change", "partial"):
            file.write_text("after")
        code = int(outcome in ("failed", "partial"))
        return f"exit_code: {code}\nDIAGNOSTIC_347"

    agent.tools["run_shell"]["run"] = command
    agent.capture_workspace_snapshot = Mock(wraps=agent.capture_workspace_snapshot)
    args = {"command": "pytest"}
    reply = agent.run_tool("run_shell", args)
    metadata = agent._last_tool_result_metadata
    assert metadata["workspace_changed"] == (outcome in ("change", "partial"))
    assert metadata["tool_status"] == {
        "failed": "error",
        "partial": "partial_success",
    }.get(outcome, "ok")
    agent.record(
        {
            "role": "tool",
            "name": "run_shell",
            "args": args,
            "content": reply,
            "tool_status": metadata["tool_status"],
        }
    )
    scans = agent.capture_workspace_snapshot.call_count
    assert "DIAGNOSTIC_347" in engine.build("inspect")[0]
    file.write_text("later")
    prompt, _ = engine.build("inspect")
    assert "DIAGNOSTIC_347" not in prompt and "stale" in prompt
    assert agent.capture_workspace_snapshot.call_count == scans + 2
    assert scans == 2
