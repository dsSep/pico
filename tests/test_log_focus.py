"""Replay the first handoff with an oracle that can only quote visible evidence."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pico.context_engine import ContextEngine


def replay(count, target, auto, stale=False, adaptive=True):
    diagnostics = [
        "FAILED test_timeout_ms expected 347 got 12",
        "AssertionError: cache_limit expected 191 got 31",
        "ERROR queue_size expected 864 got 11",
        "失败 批量大小 预期 673 实际 23",
    ]
    focus = ["test_timeout_ms", "cache_limit", "queue_size", "批量大小"][target]
    request = f"inspect {focus}"
    needle = diagnostics[target]
    prompts = []

    def complete(prompt, limit):
        prompts.append(prompt)
        return json.dumps(
            {
                "completed": [],
                "excluded": [],
                "decisions": [],
                "blockers": [],
                "goal": [{"text": "investigate", "refs": [0]}],
                "next": [
                    {"text": needle if needle in prompt else "retry", "refs": [1]}
                ],
            }
        )

    snapshot = {}
    agent = SimpleNamespace(
        max_new_tokens=512,
        session={"history": [{"role": "user", "content": request}]},
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        model_client=SimpleNamespace(complete=complete),
        current_task_state=None,
        session_store=Mock(),
        redact_text=lambda s: s.replace("TOKEN_PRIVATE", "MASKED"),
        capture_workspace_snapshot=lambda: snapshot,
    )
    engine = ContextEngine(agent, 8192, adaptive_handoff=adaptive)
    padding = "".join(f"job {i:04d} status good\n" for i in range(count))
    body = (
        "exit_code: 1\n"
        + padding
        + "\n".join(diagnostics)
        + " TOKEN_PRIVATE\n"
        + padding
        + "END_OF_LOG"
    )
    event = {"role": "tool", "name": "run_shell", "args": {"command": "pytest"}}
    event["content"] = engine.evidence.capture("run_shell", event["args"], body)
    engine.evidence.attach(event)
    engine.history.append(event)
    if stale:
        snapshot["config"] = "modified"
    if auto:
        for i in range(2):
            engine.history.append(
                {"role": "tool", "name": "search", "content": str(i) + "z" * 3000}
            )
    original = deepcopy(engine.history)
    if auto:
        _, meta = engine.build(request, auto=True)
        attempt = meta["compaction"]
    else:
        attempt = engine.compact(request)
    assert attempt and (
        attempt["status"] == "ok" or (stale and attempt.get("reason") == "no gain")
    )
    assert engine.history == original and len(prompts) == 1
    assert "TOKEN_PRIVATE" not in prompts[0]
    assert engine.budget.count(prompts[0]) <= engine.budget.limit
    if not stale:
        assert "exit_code: 1" in prompts[0] and "END_OF_LOG" in prompts[0]
    return needle, prompts[0], engine.summary_text()


@pytest.mark.parametrize("count", [80, 220])
@pytest.mark.parametrize("target", range(4))
@pytest.mark.parametrize("auto", [False, True])
def test_first_handoff(count, target, auto):
    needle, prompt, summary = replay(count, target, auto)
    assert needle in prompt and needle in summary


@pytest.mark.parametrize("auto", [False, True])
def test_never_reintroduce_stale_log(auto):
    needle, prompt, summary = replay(220, 0, auto, stale=True)
    assert needle not in prompt and needle not in summary


@pytest.mark.parametrize(
    "focus", ["", "inspect other_limit", "ERROR", "cache_limit_v2"]
)
def test_no_overlap_uses_original_excerpt(focus):
    from pico.log_focus import focused_excerpt
    from pico.token_budget import excerpt

    body = "a" * 1600 + "\nERROR cache_limit bad\n" + "b" * 1700
    assert focused_excerpt(body, 1200, focus) == excerpt(body, 1200)


def test_keep_most_specific_failure_and_bound_utf8_cost():
    from pico.log_focus import focused_excerpt
    from pico.token_budget import excerpt

    body = (
        "a" * 1600
        + "\nERROR cache_limit elsewhere\nERROR cache_limit test_sync 预期 31\n"
        + "b" * 1700
    )
    result = focused_excerpt(body, 1200, "Error in test_sync cache_limit")
    assert "预期 31" in result and "elsewhere" not in result
    assert len(result.encode()) <= len(excerpt(body, 1200).encode())


def test_legacy_control_unchanged():
    needle, prompt, summary = replay(80, 1, False, adaptive=False)
    assert needle not in prompt and needle not in summary


def test_reselect_after_resume_without_running_shell_again(tmp_path):
    from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext

    agent = Pico(
        FakeModelClient([]),
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico" / "sessions"),
        approval_policy="auto",
    )
    agent.configure_context(16000)
    body = "a" * 4300 + "\nERROR cache_limit 121\nERROR queue_size 347\n" + "b" * 4300
    run = Mock(return_value=body)
    agent.tools["run_shell"]["run"] = run
    args = {"command": "pytest"}
    reply = agent.run_tool("run_shell", args)
    assert "ERROR" not in reply
    agent.record({"role": "tool", "name": "run_shell", "args": args, "content": reply})
    resumed = Pico.from_session(
        FakeModelClient([]), agent.workspace, agent.session_store, agent.session["id"]
    )
    engine = resumed.configure_context(16000)
    for focus, expected, other in [
        ("cache_limit", "ERROR cache_limit 121", "ERROR queue_size 347"),
        ("queue_size", "ERROR queue_size 347", "ERROR cache_limit 121"),
    ]:
        prompt, _ = engine.build(focus)
        assert expected in prompt and other not in prompt
    engine.history[0]["content"] = "removed"
    assert "ERROR cache_limit 121" not in engine.build("cache_limit")[0]
    run.assert_called_once()


@pytest.mark.parametrize("spare", [128, 300, 550])
@pytest.mark.parametrize("count", [80, 220])
@pytest.mark.parametrize("mode", ["unique", "repeated", "expensive"])
def test_latest_result_under_pressure(spare, count, mode):
    agent = SimpleNamespace(
        max_new_tokens=512,
        session={"history": []},
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        redact_text=str,
        capture_workspace_snapshot=dict,
    )
    engine = ContextEngine(agent, 4096)
    target = "ERROR cache_limit expected 121"
    padding = "".join(f"job {i:04d} status good\n" for i in range(count))
    if mode == "repeated":
        padding = "job status unchanged\n" * count
    if mode == "expensive":
        engine.budget.counter = lambda s: len(s) + 900 * s.count(target)
    event = {"role": "tool", "name": "run_shell", "args": {"command": "pytest"}}
    event["content"] = engine.evidence.capture(
        "run_shell", event["args"], padding + target + "\n" + padding + "FAIL_END"
    )
    engine.evidence.attach(event)
    engine.history.append(event)
    fixed = "SYSTEM\n\nCurrent user request:\ncache_limit "
    request = "cache_limit " + "a" * (engine.budget.limit - len(fixed) - spare)
    prompt, meta = engine.build(request, auto=True)
    assert "FAIL_END" in prompt and "[0 run_shell]" in prompt
    assert prompt.endswith(request) and meta["input_estimate"] <= meta["input_limit"]
    if mode == "expensive":
        assert target not in prompt
        if spare >= 300:
            assert "pytest" in prompt
    elif spare >= 300:
        assert target in prompt
