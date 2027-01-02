"""Verify Python search evidence in real disposable workspaces."""

from unittest.mock import patch

import pytest

from pico import search_freshness
from scripts.context_freshness import check, fixture


@pytest.mark.parametrize("fallback", [True, False])
def test_docs_do_not_invalidate_python_search(tmp_path, fallback):
    if fallback:
        with patch("pico.tools.shutil.which", return_value=None):
            engine = fixture(tmp_path)
    else:
        engine = fixture(tmp_path)
    assert engine.history[1]["evidence"]["python_scope"]
    (tmp_path / "README.md").write_text("changed", encoding="utf8")
    assert not check(engine)
    assert not engine.evidence.changed_during_handoff()
    (tmp_path / "view.py").write_text("result = checkout(3)", encoding="utf8")
    assert engine.evidence.changed_during_handoff()
    assert check(engine)


@pytest.mark.parametrize(
    "name,body",
    [
        ("cart.py", "def checkout(total): return 0"),
        ("view.py", "result = 2"),
        ("test_cart.py", None),
        ("extra.py", "def checkout(x): return x"),
    ],
)
def test_code_changes_invalidate_search(tmp_path, name, body):
    engine = fixture(tmp_path)
    path = tmp_path / name
    if body is None:
        path.unlink()
    else:
        path.write_text(body, encoding="utf8")
    assert check(engine)
    assert "Stale evidence" in engine.evidence.recover({"event": 1})


def test_source_mismatch_fails_closed(tmp_path):
    engine = fixture(tmp_path)
    with patch.object(type(tmp_path), "read_bytes", side_effect=OSError):
        assert check(engine)
    assert not search_freshness.capture(
        engine.agent, "cart.py:1:def checkout(total): return 0"
    )
    assert not search_freshness.capture(engine.agent, "../outside.py:1:untrusted")
    assert search_freshness.capture(engine.agent, "README.md:1:notes") is None


def test_shell_scope_remains_workspace_wide(tmp_path):
    engine = fixture(tmp_path)
    args = {"command": "dummy"}
    event = {
        "role": "tool",
        "name": "run_shell",
        "args": args,
        "content": engine.evidence.capture("run_shell", args, "ok"),
    }
    engine.evidence.attach(event)
    engine.history.append(event)
    (tmp_path / "README.md").write_text("changed", encoding="utf8")
    assert not check(engine)
    assert engine.evidence.stale(2)
