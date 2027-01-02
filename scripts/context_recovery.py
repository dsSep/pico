"""Simulate a handoff that cites the definition and omits both companions."""

import json
from types import SimpleNamespace

from pico import FakeModelClient
from pico.context_engine import ContextEngine
from scripts.context_complements import cases


def exercise(body, focus, facts, auto, *, ref=1, keep=1):
    history = [{"role": "user", "content": focus}]
    snapshot = {"cart.py": "original"}
    reply = {
        "goal": [{"text": focus, "refs": [0]}],
        "next": [{"text": fact, "refs": [ref]} for fact in facts[:keep]],
    }
    agent = SimpleNamespace(
        max_new_tokens=768,
        session={"history": history},
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        session_store=SimpleNamespace(save=lambda _: None),
        redact_text=str,
        current_task_state=None,
        model_client=FakeModelClient([json.dumps(reply)]),
        tools={},
        capture_workspace_snapshot=lambda: snapshot,
    )
    engine = ContextEngine(agent, 4096)
    args = {"pattern": focus.split()[1]}
    event = {
        "role": "tool",
        "name": "search",
        "args": args,
        "content": engine.evidence.capture("search", args, body),
    }
    engine.evidence.attach(event)
    history.append(event)
    if auto:
        history.extend(
            {"role": "tool", "name": "search", "content": "padding " * 220}
            for _ in range(2)
        )
        engine.build("continue", auto=True)
    else:
        engine.compact()
    assert engine.state["cursor"] == 2
    (prompt,) = agent.model_client.prompts
    engine.budget.check(prompt)
    assert all(f in prompt for f in facts)
    return engine, snapshot


def profile():
    """Count snapshot calls at capture and over five independent event builds."""
    from unittest.mock import Mock

    body, focus, facts = next(cases())
    for name, content in (
        ("single", facts[0]),
        ("ambiguous", body + "\nother.py:5:def checkout(arg):"),
        ("full", body),
    ):
        snap = Mock(return_value={})
        agent = SimpleNamespace(
            session={"history": [{"role": "user", "content": focus}]},
            max_new_tokens=768,
            redact_text=str,
            capture_workspace_snapshot=snap,
        )
        engine = ContextEngine(agent, 4096)
        args = {"pattern": "checkout"}
        event = {
            "role": "tool",
            "name": "search",
            "args": args,
            "content": engine.evidence.capture("search", args, content),
        }
        engine.evidence.attach(event)
        engine.history.append(event)
        for _ in range(5):
            engine.evidence.cache.clear()
            engine.events(focus)
        print(name, snap.call_count, len(json.dumps(event).encode()))


def main():
    profile()
    for auto in (False, True):
        counts = [0, 0, 0]
        cost = 0
        for body, focus, facts in cases():
            engine, _ = exercise(body, focus, facts, auto)
            action, meta = engine.build("continue")
            cost += meta["input_estimate"]
            for i, fact in enumerate(facts):
                counts[i] += fact in action
        print("auto" if auto else "manual", *counts, cost)


if __name__ == "__main__":
    main()
