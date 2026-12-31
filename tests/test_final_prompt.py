import json

import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext


@pytest.mark.parametrize("tight", [False, True])
@pytest.mark.parametrize("tokenizer", [False, True])
def test_final_notice_budget_and_trace(tmp_path, tight, tokenizer):
    (tmp_path / "note.txt").write_text("a" * 1700 + " TARGET_END", encoding="utf8")
    args = {"path": "note.txt"}
    request = "inspect"
    client = FakeModelClient(
        [
            "<tool>" + json.dumps({"name": "read_file", "args": args}) + "</tool>",
            "<final>done</final>",
        ]
    )
    agent = Pico(
        client,
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico/sessions"),
        approval_policy="auto",
        max_steps=1,
        feature_flags={"memory": False},
    )
    counter = (lambda text: len(text.encode())) if tokenizer else None
    engine = agent.configure_context(16384, counter=counter)
    if tight:
        # Set the input limit to 25 bytes above a full tool reply, before the notice.
        engine.history.extend(
            [
                {"role": "user", "content": request},
                {
                    "role": "tool",
                    "name": "read_file",
                    "args": args,
                    "tool_status": "ok",
                    "content": agent.tools["read_file"]["run"](args),
                },
            ]
        )
        engine.budget.limit = engine.build(request)[1]["input_estimate"] + 25
        engine.history.clear()
    assert agent.ask(request) == "done"
    first, final = client.prompts
    assert "Runtime notice:" not in first
    assert "TARGET_END" in final and final.count("Runtime notice:") == 1
    assert final.count("Current user request:\ninspect") == 1
    assert engine.history[0]["content"] == request
    assert len(final.encode()) <= engine.budget.limit
    rows = [
        json.loads(x)
        for x in (agent.current_run_dir / "trace.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    meta = [x["prompt_metadata"] for x in rows if x["event"] == "prompt_built"][-1]
    assert (
        meta["input_estimate"]
        == len(final.encode())
        == engine.status()["input_estimate"]
    )
    assert meta["prompt_chars"] == len(final)
    assert engine.run_stats()["peak_input"] == max(
        len(s.encode()) for s in client.prompts
    )
