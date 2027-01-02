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


def test_comment_edits_and_source_changes(tmp_path):
    assert all(expected == actual for expected, actual in replay(tmp_path))


def test_line_shift_changes_evidence(tmp_path):
    engine = fixture(tmp_path)
    path = tmp_path / "view.py"
    path.write_bytes(b"# line moved\n" + path.read_bytes())
    assert check(engine)


def test_real_comment_in_original_results_needs_raw_validation():
    text = "cart.py:1:def checkout(total):\nother.py:1:# checkout"
    assert search_freshness.scope(text, "checkout") == "word:checkout"


def test_multiline_strings_and_incomplete_source():
    for data in (
        b'x="""abc\n# checkout\n"""',
        b'x="""abc\n# checkout',
        b"\xff # checkout",
    ):
        assert b"checkout" in search_freshness.source_view(data)[0]


def test_hash_in_directory_is_not_source_code():
    text = "tmp/#session/cart.py:1:def checkout(total):"
    assert search_freshness.scope(text, "checkout") == "function:checkout"


def test_comment_fast_path_matches_tokenizer():
    data = b"value = 42 # checkout\r\n# trailing comment\r\n"
    code, raw = search_freshness.source_view(data)
    assert b"checkout" not in code
    assert raw == b"value = 42 # checkout"
    for prefix in (b's = "# literal"\n', b"s = '# literal'\n"):
        code, raw = search_freshness.source_view(prefix + data)
        assert b"checkout" not in code and b"# literal" in code
        assert raw == prefix + b"value = 42 # checkout"


def test_large_input_keeps_raw_match():
    data = b"# checkout\n" + b"x" * 262144
    assert search_freshness.source_view(data) == (data, data)
