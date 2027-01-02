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
