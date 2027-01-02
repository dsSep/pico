"""Large workspace behavior and invalidation invariants."""

from pathlib import Path

from scripts.context_large import edits, inspect, populate


def test_large_scope_and_same_size_rewrite(tmp_path):
    agent = populate(tmp_path, 3)
    assert edits(agent)[:4] == (True, True, True, True)


def test_dependency_is_checked_after_new_import(tmp_path):
    agent = populate(tmp_path, 0)
    (tmp_path / "consumer.py").write_text("from cart0 import preview_000")
    baseline = inspect(agent)
    path = tmp_path / "cart0.py"
    path.write_bytes(path.read_bytes().replace(b"return 10", b"return 11"))
    assert inspect(agent) != baseline


def test_single_large_file_does_not_disable_guard(tmp_path):
    agent = populate(tmp_path, 0)
    (tmp_path / "filler.py").write_bytes(b"#" + b"x" * 3_145_728)
    assert edits(agent)[0]


def test_race_between_passes_fails_closed(tmp_path, monkeypatch):
    agent = populate(tmp_path, 0)
    original = Path.read_bytes
    seen = set()

    def race(path):
        if path in seen:
            return original(path) + b"# changed"
        seen.add(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", race)
    assert inspect(agent) is None


def test_warm_and_one_edited_file(tmp_path):
    from scripts.context_large import observe

    agent = populate(tmp_path, 0)
    base, _, _ = observe(agent)
    assert observe(agent) == (base, 8, 0)
    assert edits(agent)[4:] == (9, 1)


def test_new_candidate_cannot_reuse_old_bit_positions(tmp_path):
    agent = populate(tmp_path, 0)
    (tmp_path / "consumer.py").write_text("import cart0\ncart0.aaa()")
    inspect(agent)
    path = tmp_path / "cart0.py"
    path.write_bytes(path.read_bytes().replace(b"preview_000", b"aaa"))
    before = inspect(agent)
    path.write_bytes(path.read_bytes().replace(b"return 10", b"return 11"))
    assert inspect(agent) != before


def test_same_bytes_at_new_path_recheck_ownership(tmp_path):
    agent = populate(tmp_path, 0)
    digest = inspect(agent)
    copy = tmp_path / "copy.py"
    copy.write_bytes((tmp_path / "cart0.py").read_bytes())
    assert inspect(agent) != digest
    copy.unlink()
    assert inspect(agent) == digest


def test_removed_cached_file_between_passes_fails_closed(tmp_path, monkeypatch):
    from pico import search_freshness

    agent = populate(tmp_path, 0)
    assert inspect(agent)
    (tmp_path / "new.py").write_text("pass")
    original = search_freshness.sources
    scans = 0

    def race(root):
        nonlocal scans
        scans += 1
        if scans == 2:
            (root / "cart0.py").unlink()
        yield from original(root)

    monkeypatch.setattr(search_freshness, "sources", race)
    assert inspect(agent) is None
