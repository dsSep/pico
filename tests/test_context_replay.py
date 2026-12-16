"""Offline context replay. Checks visible evidence, not a model's task accuracy."""

import json

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext


def test_context_replay(tmp_path):
    source = tmp_path / "auth.py"
    source.write_text("x" * 5500 + "OLD_RETURN_500", encoding="utf8")
    handoff = {
        "goal": [{"text": "Fix login", "refs": [0]}],
        "next": [{"text": "Check OLD_RETURN_500", "refs": [1]}],
        "completed": [],
        "decisions": [],
        "excluded": [],
        "blockers": [],
    }
    agent = Pico(
        FakeModelClient([json.dumps(handoff)]),
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico/sessions"),
        approval_policy="auto",
    )
    engine = agent.configure_context(16384)
    rule = "Never change schema."
    agent.record({"role": "user", "content": rule})
    args = {"path": "auth.py"}
    content = agent.run_tool("read_file", args)
    agent.record(
        {"role": "tool", "name": "read_file", "args": args, "content": content}
    )
    for i in range(12):
        agent.record(
            {
                "role": "tool",
                "name": "run_shell",
                "args": {"command": "pytest"},
                "content": f"job {i} " + "x" * 2500 + " FAILED_END",
            }
        )

    rows = {}

    def measure(label, text):
        rows[label] = {
            "chars": len(text),
            "constraint": rule in text,
            "error_tail": "FAILED_END" in text,
            "old_fact": "OLD_RETURN_500" in text,
            "recheck": "Stale evidence" in text,
        }

    measure("last_two", "\n".join(event["content"] for event in engine.history[-2:]))
    agent.context_engine = None
    measure("legacy", agent.prompt("Continue"))
    agent.context_engine = engine
    measure("budget_only", agent.prompt("Continue"))
    prompt, meta = engine.build("Continue", auto=True)
    assert meta["compaction"]["status"] == "ok"
    measure("handoff", prompt)
    source.write_text("NEW_RETURN_401", encoding="utf8")
    measure("after_edit", agent.prompt("Continue"))
    print(json.dumps(rows, indent=2))
    assert rows["handoff"]["old_fact"]
    assert rows["handoff"]["error_tail"] and rows["handoff"]["constraint"]
    assert rows["after_edit"]["recheck"] and not rows["after_edit"]["old_fact"]
