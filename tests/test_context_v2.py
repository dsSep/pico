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
