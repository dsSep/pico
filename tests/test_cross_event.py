"""Cross-event evidence replay with measured space after the recent suffix."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from pico.context_engine import ContextEngine


def shell(text):
    return {
        "role": "tool",
        "name": "run_shell",
        "args": {"command": "pytest"},
        "content": text,
    }


def replay(slack, keys, auto=True, *, guard="", adaptive=True):
    history = []
    expected = []
    for i, key in enumerate(keys):
        failure = f"ERROR {key} expected {321 + i} got 0"
        history.append(shell("exit_code: 1\n" + "z" * 550 + "\n" + failure + "\nEND"))
        expected.append(failure)
    history.append(shell("ERROR other_setting expected 444\n" + "a" * 850))
    history.append(shell("x" * 750 + "\nUNRELATED"))
    pivot = len(history)
    history.append(shell("exit_code: 0\nBEGIN\n" + "b" * 810 + "\nDONE"))
    history[-1]["args"]["command"] = "build"
    if guard == "success":
        history[-1]["args"]["command"] = "pytest"
    if guard == "hidden_success":
        history[pivot - 1] = shell("exit_code: 0\n" + "x" * 750 + "\nPASSED")
    if guard == "error":
        history[-1]["content"] = "exit_code: 1\n" + "b" * 810 + "\nERROR auth_db"
    if guard == "read":
        history[-1]["name"] = "read_file"
    history.extend([shell("A" * 690 + "\nRECENT_A"), shell("B" * 690 + "\nRECENT_B")])
    agent = SimpleNamespace(
        session={"history": history},
        max_new_tokens=512,
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        capture_workspace_snapshot=dict,
    )
    engine = ContextEngine(agent, 4096, adaptive_handoff=adaptive)
    engine.cooldown = len(history) + 3
    engine.state["pins"] = ["Never edit secrets."]
    if guard == "stale":
        history[0]["evidence"] = {"path": None, "digest": "old", "body": expected[0]}
    if guard == "cursor":
        engine.state["cursor"] = 1
    if guard == "counter":
        engine.budget.counter = lambda text: (
            len(text.encode()) + 2000 * text.count("expected 321")
        )
    focus = "inspect " + " ".join(keys) + " "
    fixed, _ = engine.baseline(None)
    suffix = [line for index, line in engine.events() if index >= pivot]
    base = "\n\n".join(
        [*fixed, "Workspace:\n", *suffix, "Current user request:\n" + focus]
    )
    request = focus + "x" * (engine.budget.limit - engine.budget.count(base) - slack)
    old = deepcopy(agent.session)
    prompt, meta = engine.build(request, auto=auto)
    assert old == agent.session
    assert "Never edit secrets." in prompt and prompt.endswith(request)
    assert "Workspace:" in prompt
    assert all(line in prompt for line in suffix[-2:])
    assert meta["input_estimate"] <= meta["input_limit"]
    assert "other_setting" not in prompt
    return expected, prompt, meta


@pytest.mark.parametrize("slack", [300, 20])
@pytest.mark.parametrize(
    "keys",
    [
        ["cache_limit"],
        ["批量大小"],
        ["test_timeout", "queue_size"],
        ["cache_limit", "批量大小"],
    ],
)
@pytest.mark.parametrize("auto", [True, False])
def test_cross_event(slack, keys, auto):
    expected, prompt, meta = replay(slack, keys, auto)
    assert all(line in prompt for line in expected)
    assert [prompt.index(line) for line in expected] == sorted(
        prompt.index(line) for line in expected
    )
    assert "BEGIN" in prompt and "DONE" in prompt
    assert meta["dropped_events"] == 2
    assert meta["diagnostic_events"] == list(range(len(keys)))
    assert meta["shortened_events"] == ([len(keys) + 2] if slack == 20 else [])
    assert ("b" * 810 in prompt) == (slack == 300)


@pytest.mark.parametrize(
    "guard", ["stale", "cursor", "counter", "read", "error", "legacy"]
)
def test_no_unsafe_replacement(guard):
    expected, prompt, _ = replay(
        20 if guard in ("read", "error") else 300,
        ["cache_limit"],
        guard=guard,
        adaptive=guard != "legacy",
    )
    assert expected[0] not in prompt
    assert "b" * 810 in prompt


def test_newest_duplicate_does_not_exclude_another_requested_failure():
    from pico.log_focus import historical_diagnostics

    history = [shell("ERROR queue_size 78")] + [
        shell(f"FAILED cache_limit {i}") for i in range(8)
    ]
    events = [
        (i, f"[{i} run_shell] pytest\n" + item["content"])
        for i, item in enumerate(history)
    ]
    rows = historical_diagnostics(events, history, "queue_size cache_limit", [])
    assert [i for i, _, _ in rows] == [8, 0]
    assert (
        historical_diagnostics(events, history, "queue_size", ["queue_size passed"])
        == []
    )


@pytest.mark.parametrize("guard", ["success", "hidden_success"])
@pytest.mark.parametrize("slack", [20, 300])
def test_success_supersedes_previous_failure(guard, slack):
    expected, prompt, _ = replay(slack, ["cache_limit"], guard=guard)
    assert expected[0] not in prompt
    assert "b" * 810 in prompt


@pytest.mark.parametrize("case", ["older", "different", "stale", "rejected", "nonzero"])
def test_only_a_valid_later_success_suppresses_a_failure(case):
    from pico.log_focus import historical_diagnostics

    first = shell("exit_code: 1\nERROR cache_limit 301")
    second = shell("exit_code: 0\nall passed")
    if case == "different":
        second["args"]["command"] = "pytest -k unrelated"
    if case == "rejected":
        second["tool_status"] = "rejected"
    if case == "nonzero":
        second["content"] = "exit_code: 1\nfailed"
    history = [second, first] if case == "older" else [first, second]
    events = [
        (i, f"[{i} run_shell] pytest\n" + item["content"])
        for i, item in enumerate(history)
    ]
    if case == "stale":
        events[1] = (1, "[1 stale] Recheck workspace")
    rows = historical_diagnostics(events, history, "cache_limit", [])
    assert len(rows) == 1 and rows[0][1] == "ERROR cache_limit 301"
