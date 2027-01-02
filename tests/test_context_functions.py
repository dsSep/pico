"""Function scope must keep everything needed to validate original search rows."""

from types import SimpleNamespace

import pytest

from pico import search_freshness
from scripts.context_functions import BASE, RELEVANT, UNRELATED, capture, target_only


@pytest.mark.parametrize("source", UNRELATED.values(), ids=UNRELATED.keys())
def test_unrelated_tail(tmp_path, source):
    agent = SimpleNamespace(root=tmp_path)
    assert capture(agent, source) == capture(agent, BASE)


@pytest.mark.parametrize("source", RELEVANT.values(), ids=RELEVANT.keys())
def test_relevant_change(tmp_path, source):
    agent = SimpleNamespace(root=tmp_path)
    assert capture(agent, source) != capture(agent, BASE)


def test_ast_only_misses_dependency_change():
    assert target_only(BASE) == target_only(RELEVANT["transitive"])


def test_legacy_code_digest(tmp_path):
    agent = SimpleNamespace(root=tmp_path)
    capture(agent, BASE)
    old = search_freshness.fingerprint(agent, symbol="code:checkout")
    capture(agent, UNRELATED["edit"])
    assert old != search_freshness.fingerprint(agent, symbol="code:checkout")


def test_dynamic_lookup_does_not_discard_helpers(tmp_path):
    agent = SimpleNamespace(root=tmp_path)
    source = BASE.replace("price(total)", "globals()[total]()")
    assert capture(agent, source) != capture(
        agent, source.replace("return 10", "return 11")
    )


@pytest.mark.parametrize(
    "consumer",
    [
        "from cart import checkout, preview\nvalue = checkout(preview())",
        "from cart import preview as render\nvalue = render()",
        "import cart\nvalue = cart.preview()",
    ],
)
def test_cross_file_reference_keeps_helper(tmp_path, consumer):
    (tmp_path / "view.py").write_text(consumer)
    agent = SimpleNamespace(root=tmp_path)
    assert capture(agent, BASE) != capture(agent, UNRELATED["edit"])


def test_guard_budget_falls_back_to_file(tmp_path, monkeypatch):
    agent = SimpleNamespace(root=tmp_path)
    monkeypatch.setattr(search_freshness, "_MAX_SOURCE_BYTES", 5)
    assert capture(agent, BASE) != capture(agent, UNRELATED["edit"])


def test_guard_is_not_cached_across_edits(tmp_path):
    agent = SimpleNamespace(root=tmp_path)
    before = capture(agent, BASE)
    consumer = tmp_path / "client.py"
    consumer.write_text("import cart\ncart.preview()")
    assert capture(agent, BASE) != before
    consumer.write_text("x = 1")
    assert capture(agent, BASE) == before
