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
