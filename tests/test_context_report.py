"""Compare run totals with the actual trace, including multi-step tool loops."""

import json

import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext


def artifacts(agent):
    root = agent.current_run_dir
    trace = [
        json.loads(line)
        for line in (root / "trace.jsonl").read_text(encoding="utf8").splitlines()
    ]
    return json.loads((root / "report.json").read_text(encoding="utf8")), trace


@pytest.mark.parametrize("success", [True, False])
def test_report_keeps_early_compaction_and_resets(tmp_path, success):
    (tmp_path / "note.txt").write_text("ok", encoding="utf8")
    summary = json.dumps(
        {
            "goal": [{"text": "PRIVATE_A", "refs": [0]}],
            "next": [{"text": "inspect", "refs": [1]}],
        }
    )
    client = FakeModelClient(
        [
            summary if success else "{}",
            '<tool>{"name":"read_file","args":{"path":"note.txt"}}</tool>',
            "<final>done</final>",
            "<final>next</final>",
        ]
    )
    agent = Pico(
        client,
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico/sessions"),
        approval_policy="auto",
    )
    engine = agent.configure_context(16384)
    engine.history.append({"role": "user", "content": "PRIVATE_A"})
    for i in range(12):
        engine.history.append(
            {
                "role": "tool",
                "name": "search",
                "args": {},
                "content": str(i) + "x" * 1700,
            }
        )
    assert agent.ask("inspect") == "done"
    report, trace = artifacts(agent)
    prompts = [r["prompt_metadata"] for r in trace if r["event"] == "prompt_built"]
    attempts = [r for r in trace if r["event"] == "compaction_finished"]
    assert len(prompts) == 2 and len(attempts) == 1
    assert report["prompt_metadata"]["compaction"] is None
    stats = report["context_stats"]
    assert stats["prompts"] == 2 and stats["attempts"] == 1
    assert stats["committed"] == int(success) and stats["fallbacks"] == int(not success)
    assert stats["peak_input"] == max(r["input_estimate"] for r in prompts)
    assert stats["committed_events"] == engine.state["cursor"]
    assert stats["duration_ms"] == attempts[0]["duration_ms"]
    assert stats["estimated_reduction"] == (
        attempts[0]["replaced_tokens"] - attempts[0]["summary_tokens"] if success else 0
    )
    assert "PRIVATE" not in json.dumps(stats)
    assert stats == json.loads(engine.command("/context"))["run"]
    assert agent.ask("next") == "next"
    later, _ = artifacts(agent)
    assert later["context_stats"]["attempts"] == 0
    assert later["context_stats"]["prompts"] == 1
