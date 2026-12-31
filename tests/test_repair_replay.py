"""Scripted model, real tool execution, persisted handoff and file verification."""

import json
import os
import re
import shlex
import subprocess
import sys

import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext
from pico.compactor import INSTRUCTIONS


def tool(name, **args):
    return "<tool>" + json.dumps({"name": name, "args": args}) + "</tool>"


class RepairClient(FakeModelClient):
    """No access to the fixture's expected value. Use only the supplied prompt."""

    def __init__(self, command, inspect_files=False):
        super().__init__([])
        self.command = command
        self.steps = 0
        self.inspect_files = inspect_files

    def complete(self, prompt, max_new_tokens, **kwargs):
        self.prompts.append(prompt)
        failure = re.search(r"ERROR cache_limit expected (\d+) got (\d+)", prompt)
        if prompt.startswith(INSTRUCTIONS):
            shell_id = int(re.search(r"\[(\d+) run_shell error\]", prompt)[1])
            return json.dumps(
                {
                    "goal": [{"text": "repair configuration", "refs": [shell_id - 1]}],
                    "next": [
                        {
                            "text": failure[0] if failure else "missing result",
                            "refs": [shell_id],
                        }
                    ],
                }
            )
        if self.inspect_files:
            self.steps += 1
            if self.steps <= 2:
                return tool("read_file", path=f"notes{self.steps}.txt")
            return "<final>inspected</final>"
        self.steps += 1
        if self.steps == 1:
            if not failure:
                return "<final>missing</final>"
            return tool(
                "patch_file",
                path="settings.txt",
                old_text="cache_limit=" + failure[2],
                new_text="cache_limit=" + failure[1],
            )
        if self.steps == 2:
            return tool("run_shell", command=self.command)
        return (
            "<final>verified</final>"
            if "CHECK_PASSED" in prompt
            else "<final>unverified</final>"
        )


def prime_checkpoint(agent, rounds, request):
    """Persist a deliberately generic summary, then reload from disk each time."""
    for step in range(rounds):
        index = len(agent.session["history"])
        summary = json.dumps(
            {
                "goal": [{"text": "investigate configuration", "refs": [index]}],
                "next": [{"text": "run checks", "refs": [index]}],
            }
        )
        agent.model_client = FakeModelClient(
            ["<final>" + "progress " * 90 + "</final>", summary]
        )
        engine = agent.configure_context(32768)
        agent.ask(request if step == 0 else "Continue")
        assert engine.compact()["status"] == "ok"
        assert engine.state["cursor"] == index + 2
        agent = Pico.from_session(
            FakeModelClient([]),
            agent.workspace,
            agent.session_store,
            agent.session["id"],
            approval_policy="auto",
        )
    return agent


def run_repair(
    root,
    focus="",
    *,
    stale=False,
    request="Investigate cache_limit",
    target=347,
    followup=None,
    prior_rounds=0,
    prior_request="Investigate cache_limit",
):
    if followup:
        for number in (1, 2):
            (root / f"notes{number}.txt").write_text(
                "unrelated note " * 350, encoding="utf8"
            )
    settings = root / "settings.txt"
    settings.write_text("cache_limit=17\nuntouched=true\n", encoding="utf8")
    (root / "check.py").write_text(
        "from pathlib import Path\n"
        "value=int(Path('settings.txt').read_text().splitlines()[0].split('=')[1])\n"
        f"if value!={target}:\n"
        "    for i in range(300): print('checking node',i)\n"
        f"    print('ERROR cache_limit expected {target} got', value)\n"
        "    for i in range(300): print('cleanup node',i)\n"
        "    raise SystemExit(1)\n"
        "print('CHECK_PASSED')\n",
        encoding="utf8",
    )
    command = (subprocess.list2cmdline if os.name == "nt" else shlex.join)(
        [sys.executable, "check.py"]
    )
    model = FakeModelClient(
        [tool("run_shell", command=command), "<final>diagnosed</final>"]
    )
    agent = Pico(
        model,
        WorkspaceContext.build(root),
        SessionStore(root / ".pico/sessions"),
        approval_policy="auto",
    )
    if prior_rounds:
        agent = prime_checkpoint(agent, prior_rounds, prior_request)
        agent.model_client = model
    start = len(agent.session["history"])
    engine = agent.configure_context(32768)
    assert agent.ask(request) == "diagnosed"
    event = engine.history[start + 1]
    assert event["tool_status"] == "error"
    assert "ERROR cache_limit" not in event["content"]
    assert "ERROR cache_limit" in event["evidence"]["body"]
    if followup:
        agent.model_client = RepairClient(command, inspect_files=True)
        engine = agent.configure_context(14000)
        assert agent.ask(followup) == "inspected"
        assert engine.state.get("count") == prior_rounds + 1, agent.last_prompt_metadata
        assert engine.state["cursor"] >= start + 2
    else:
        agent.model_client = RepairClient(command)
        attempt = json.loads(engine.command("/compact", focus))
        assert attempt["status"] == "ok" and attempt["cursor"] == start + 3
    cursor = engine.state["cursor"]
    boundary = len(engine.history)
    if stale:
        settings.write_text("cache_limit=29\nuntouched=true\n", encoding="utf8")
    client = RepairClient(command)
    resumed = Pico.from_session(
        client,
        agent.workspace,
        agent.session_store,
        agent.session["id"],
        approval_policy="auto",
    )
    current = resumed.configure_context(32768)
    assert current.state["cursor"] == cursor
    result = resumed.ask("Continue the repair and verify.")
    calls = [
        (e["name"], e["tool_status"])
        for e in current.history[boundary:]
        if e["role"] == "tool"
    ]
    return result, calls, settings.read_text(encoding="utf8"), client.prompts


@pytest.mark.parametrize("focus", ["cache_limit", ""])
def test_repair_after_handoff(tmp_path, focus):
    result, calls, contents, prompts = run_repair(tmp_path, focus)
    assert result == "verified" and calls == [("patch_file", "ok"), ("run_shell", "ok")]
    assert contents == "cache_limit=347\nuntouched=true\n"
    assert "CHECK_PASSED" in prompts[-1]


def test_stale_handoff_does_not_patch(tmp_path):
    result, calls, contents, prompts = run_repair(tmp_path, "cache_limit", stale=True)
    assert result == "missing" and not calls and "cache_limit=29" in contents
    assert "ERROR cache_limit" not in prompts[0]


def test_implicit_focus_is_local_and_scoped_to_active_user(tmp_path):
    model = FakeModelClient(["{}"])
    agent = Pico(
        model,
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico/sessions"),
    )
    engine = agent.configure_context(16384)
    engine.history.extend(
        [
            {"role": "user", "content": "older_key"},
            {"role": "user", "content": "newer_key"},
            {"role": "assistant", "content": "assistant_key"},
            {"role": "tool", "name": "run_shell", "content": "ERROR unrelated_key"},
        ]
    )
    assert engine.handoff_focus("") == "newer_key"
    assert engine.handoff_focus("explicit") == "explicit"
    engine.compact()
    assert model.prompts[0].count("newer_key") == 1
    assert '"focus": ""' in model.prompts[0]
    engine.state["cursor"] = 2
    assert engine.handoff_focus("") == ""
    engine.state["cursor"] = 0
    engine.adaptive_handoff = False
    assert engine.handoff_focus("") == ""


@pytest.mark.parametrize("followup", ["inspect cache_limit", "继续", "Continue"])
def test_automatic_repair_after_short_followup(tmp_path, followup):
    result, calls, contents, _ = run_repair(tmp_path, followup=followup, target=583)
    assert result == "verified" and calls == [("patch_file", "ok"), ("run_shell", "ok")]
    assert contents == "cache_limit=583\nuntouched=true\n"


@pytest.mark.parametrize(
    "followup", ["继续检查 queue_size", "Continue with queue_size"]
)
def test_changed_focus_does_not_restore_unrelated_failure(tmp_path, followup):
    result, calls, contents, prompts = run_repair(
        tmp_path, followup=followup, target=583
    )
    assert result == "missing" and not calls
    assert "ERROR cache_limit" not in prompts[0]
    assert contents == "cache_limit=17\nuntouched=true\n"


def test_implicit_focus_cannot_bypass_stale_check(tmp_path):
    result, calls, contents, prompts = run_repair(tmp_path, followup="继续", stale=True)
    assert result == "missing" and not calls
    assert "ERROR cache_limit" not in prompts[0]
    assert contents == "cache_limit=29\nuntouched=true\n"


@pytest.mark.parametrize(
    "rounds,request_text,followup",
    [
        (1, "继续", None),
        (2, "Continue", None),
        (1, "Continue", "继续"),
        (2, "继续", "Continue"),
    ],
)
def test_cross_checkpoint_repair(tmp_path, rounds, request_text, followup):
    result, calls, contents, prompts = run_repair(
        tmp_path,
        request=request_text,
        prior_rounds=rounds,
        followup=followup,
        target=713,
    )
    assert result == "verified" and calls == [("patch_file", "ok"), ("run_shell", "ok")]
    assert contents == "cache_limit=713\nuntouched=true\n"
    assert "Investigate cache_limit" not in prompts[0]


@pytest.mark.parametrize(
    "options",
    [
        {"request": "Check queue_size instead"},
        {"request": "继续", "focus": "queue_size"},
        {"request": "Continue", "prior_request": "Check queue_size"},
        {"request": "继续", "stale": True},
    ],
    ids=["switch", "explicit", "different_source", "changed_file"],
)
def test_checkpoint_guards(tmp_path, options):
    result, calls, contents, prompts = run_repair(tmp_path, prior_rounds=1, **options)
    assert result == "missing" and calls == []
    original = 29 if options.get("stale") else 17
    assert contents == f"cache_limit={original}\nuntouched=true\n"
    assert "ERROR cache_limit" not in prompts[0]
