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


def test_new_reference_in_previously_unrelated_file(tmp_path):
    engine = fixture(tmp_path)
    other = tmp_path / "other.py"
    other.write_text("value = 43", encoding="utf8")
    assert not check(engine)
    other.write_text("value = CHECKOUT(2)", encoding="utf8")
    assert check(engine)


def test_existing_file_still_matters_after_last_match_removed(tmp_path):
    engine = fixture(tmp_path)
    (tmp_path / "view.py").write_text("result = 1", encoding="utf8")
    assert check(engine)


def test_regex_and_unrelated_patterns_keep_broad_scope():
    text = "a.py:1:def checkout(total):\nb.py:4:checkout(total)"
    assert search_freshness.literal(text, "checkout") == "checkout"
    assert search_freshness.literal(text, "check.*") is None
    assert search_freshness.literal(text, "total") is None
    assert search_freshness.literal(text + "\nc.py:1:other()", "checkout") is None


def test_previous_broad_digest_survives_upgrade(tmp_path):
    engine = fixture(tmp_path)
    evidence = engine.history[1]["evidence"]
    evidence.pop("search_symbol")
    evidence["digest"] = search_freshness.fingerprint(engine.agent)
    assert not check(engine)
    (tmp_path / "other.py").write_text("value = 43", encoding="utf8")
    assert check(engine)


def test_batch_rechecks_once_and_isolates_changed_symbol(tmp_path):
    from pathlib import Path

    from scripts.context_freshness import multi

    engine = multi(tmp_path)
    read = Path.read_bytes
    with patch.object(Path, "read_bytes", autospec=True, side_effect=read) as reads:
        assert not any("stale]" in line for _, line in engine.events())
        assert reads.call_count == 10
        (tmp_path / "configure_view.py").write_text("result = configure(3)")
        assert engine.evidence.changed_during_handoff()
        assert reads.call_count == 20
        assert [i for i, line in engine.events() if "stale]" in line] == [7]
        assert reads.call_count == 30
