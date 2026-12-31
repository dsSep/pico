"""Compare incremental byte estimates with a full-render counter."""

from math import ceil
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pico.context_engine import ContextEngine


def session(scale, window, full=False, adaptive=True):
    history = [
        {"role": "user", "content": "Never edit config.py."},
        {"role": "user", "content": "继续 🧪"},
    ]
    history.extend(
        {
            "role": "tool",
            "name": "search",
            "args": {"path": f"file-{i}.py"},
            "content": f'步骤 "{i}"\\n\n' + "✅abc" * (i % 9 + 1),
        }
        for i in range(103)
    )
    history.append({"role": "user", "content": "继续 🧪"})
    agent = SimpleNamespace(
        max_new_tokens=768,
        prefix="SYSTEM\nWorkspace:\n模块",
        session={"history": history},
        workspace=SimpleNamespace(project_docs={"AGENTS.md": "保留原文"}),
        feature_enabled=lambda _: False,
        model_client=Mock(),
        redact_text=str,
        session_store=Mock(),
    )
    engine = ContextEngine(agent, window, adaptive_handoff=adaptive)
    engine.budget.scale = scale
    if full:
        engine.budget.counter = lambda s: ceil(len(s.encode("utf8")) * scale)
    engine.state.update(
        pins=["Keep ABI."],
        cursor=2,
        summary={
            "goal": [{"text": "继续 🧪", "refs": [1]}],
            "next": [{"text": "check", "refs": [0]}],
            "decisions": [],
            "completed": [],
            "blockers": [],
            "excluded": [],
        },
    )
    return engine


@pytest.mark.parametrize("scale", [1.0, 0.85, 0.4913, 0.35])
@pytest.mark.parametrize("window", [2560, 4096, 8192, 16384])
def test_same_window_as_complete_count(scale, window):
    for extra in range(6):
        engine = session(scale, window + extra)
        reference = session(scale, window + extra, True)
        prompt, meta = engine.build("继续 🧪")
        expected, other = reference.build("继续 🧪")
        assert prompt == expected
        meta.pop("count_method")
        other.pop("count_method")
        assert meta == other


def test_default_window_does_not_recount_growing_prefix():
    engine = session(1.0, 32768)
    engine.budget.count = Mock(wraps=engine.budget.count)
    prompt, meta = engine.build("继续 🧪")
    assert meta["dropped_events"] == 0
    assert engine.budget.count.call_count < 20
    assert meta["input_estimate"] == len(prompt.encode("utf8"))
