from copy import deepcopy
from types import SimpleNamespace

import pytest

from pico.context_engine import ContextEngine


def scenario(char, spare, checkpoint):
    agent = SimpleNamespace(
        max_new_tokens=512,
        session={"history": []},
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
    )
    engine = ContextEngine(agent, 4096)
    engine.history.append({"role": "user", "content": "Never change schema."})
    engine.state["cursor"] = 1
    if checkpoint:
        engine.state["summary"] = {
            "goal": [{"text": "fix API", "refs": [0]}],
            "completed": [
                {"text": "x" * 180, "refs": [0]},
                {"text": "y" * 180, "refs": [0]},
            ],
            "next": [{"text": "verify tests", "refs": [0]}],
            "decisions": [],
            "excluded": [],
            "blockers": [],
        }
    engine.history.append(
        {"role": "tool", "name": "run_shell", "content": char * 1800 + " FAIL_347"}
    )
    fixed, _ = engine.baseline(None)
    overhead = engine.budget.count("\n\n".join([*fixed, "Current user request:\n"]))
    request = "a" * (engine.budget.limit - overhead - spare)
    before = deepcopy(agent.session)
    prompt, meta = engine.build(request, auto=True)
    assert agent.session == before
    assert prompt.endswith(request) and "Never change schema." in prompt
    assert meta["input_estimate"] <= meta["input_limit"]
    return engine, prompt, meta


@pytest.mark.parametrize("char", ["x", "错"])
@pytest.mark.parametrize("spare", [128, 256, 384, 768, 2048])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_latest_failure_survives(char, spare, checkpoint):
    engine, prompt, meta = scenario(char, spare, checkpoint)
    assert "[1 run_shell]" in prompt and "FAIL_347" in prompt
    assert meta["dropped_events"] == 0
    if checkpoint:
        assert "verify tests" in engine.build("continue")[0]


def test_partial_checkpoint_keeps_sources_and_restores_full_state():
    engine, prompt, meta = scenario("x", 256, True)
    assert '"partial":true' in prompt and '"text":"fix API","refs":[0]' in prompt
    assert "x" * 180 not in prompt and meta["omitted_summary_facts"] == 2
    full, meta = engine.build("continue")
    assert meta["omitted_summary_facts"] == 0 and "x" * 180 in full


def test_no_room_for_even_a_marker():
    _, prompt, meta = scenario("错", 1, True)
    assert "Handoff" not in prompt
    assert meta["omitted_summary_facts"] == 4 and meta["dropped_events"] == 1
