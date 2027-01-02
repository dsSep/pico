"""Check source matching across both new and persisted search scopes."""

from pico import search_freshness
from scripts.context_freshness import check, fixture
from scripts.context_source_edits import RELEVANT, UNRELATED, replay


def test_distinct_identifiers_and_code_changes(tmp_path):
    rows = list(replay(tmp_path))
    assert len(rows) == len(UNRELATED) + len(RELEVANT)
    assert all(actual for expected, actual in rows if expected)
    assert not any(actual for _, actual in rows[4:7])


def test_legacy_substring_fingerprint_is_not_reinterpreted(tmp_path):
    engine = fixture(tmp_path)
    evidence = engine.history[1]["evidence"]
    evidence["search_symbol"] = "checkout"
    evidence["digest"] = search_freshness.fingerprint(engine.agent, symbol="checkout")
    assert not check(engine)
    (tmp_path / "other.py").write_text("checkout_preview = 3")
    assert check(engine)


def test_mixed_original_lines_keep_substring_scope():
    text = "cart.py:1:def checkout(total):\nother.py:1:checkout_preview = 1"
    assert search_freshness.scope(text, "checkout") == "checkout"
