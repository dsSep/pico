"""Offline search freshness checks on a disposable mixed workspace."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from pico import Pico
from pico.context_engine import ContextEngine
from pico.tools import tool_search


def fixture(root):
    for name, text in (
        ("cart.py", "def checkout(total): return total"),
        ("view.py", "result = checkout(2)"),
        ("test_cart.py", "assert checkout(1) == 1"),
        ("other.py", "value = 42"),
        ("README.md", "notes"),
    ):
        (root / name).write_text(text, encoding="utf8")
    agent = SimpleNamespace(
        root=root,
        path=lambda p: root / p,
        redact_text=str,
        max_new_tokens=768,
        session={
            "history": [{"role": "user", "content": "repair checkout in cart.py"}]
        },
    )
    agent.capture_workspace_snapshot = lambda: Pico.capture_workspace_snapshot(agent)
    engine = ContextEngine(agent, 4096)
    args = {"pattern": "checkout"}
    text = tool_search(agent, args)
    event = {
        "role": "tool",
        "name": "search",
        "args": args,
        "content": engine.evidence.capture("search", args, text),
    }
    engine.evidence.attach(event)
    assert "search_task" in event["evidence"]
    engine.history.append(event)
    return engine


def check(engine):
    engine.evidence.cache.clear()
    return engine.evidence.stale(1)


def multi(root):
    names = ["request", "calculate", "configure"]
    for name in names:
        (root / (name + ".py")).write_text(f"def {name}(total): return total")
        (root / (name + "_view.py")).write_text(f"result = {name}(1)")
    engine = fixture(root)
    for name in names:
        engine.history.append({"role": "user", "content": "repair " + name})
        args = {"pattern": name}
        body = tool_search(engine.agent, args)
        event = {
            "role": "tool",
            "name": "search",
            "args": args,
            "content": engine.evidence.capture("search", args, body),
        }
        engine.evidence.attach(event)
        engine.history.append(event)
    return engine


def main():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for i in range(240):
            ext = "py" if i % 10 == 0 else "md"
            (root / f"extra{i}.{ext}").write_bytes(b"# filler\n" * 512)
        engine = fixture(root)
        reads = []
        read = Path.read_bytes

        def track(path):
            data = read(path)
            reads.append(len(data))
            return data

        with patch.object(Path, "read_bytes", track):
            assert not check(engine)
        times = []
        for _ in range(7):
            start = perf_counter()
            assert not check(engine)
            times.append((perf_counter() - start) * 1000)
        print("reads bytes median_ms", len(reads), sum(reads), round(median(times), 2))
        for name, value in (
            ("README.md", "new notes"),
            ("other.py", "value = 43"),
            ("cart.py", "def checkout(total): return 0"),
            ("view.py", "result = checkout(3)"),
            ("test_cart.py", None),
            ("new.py", "def checkout(value): return value"),
        ):
            path = root / name
            before = path.read_bytes() if path.exists() else None
            try:
                if value is None:
                    path.unlink()
                else:
                    path.write_text(value, encoding="utf8")
                print(name, "stale" if check(engine) else "kept")
            finally:
                if before is None:
                    path.unlink()
                else:
                    path.write_bytes(before)

        engine = multi(root)
        with patch.object(Path, "read_bytes", track):
            reads.clear()
            engine.events("repair configure")
            print("events", len(reads))
            reads.clear()
            assert not engine.evidence.changed_during_handoff()
            print("handoff", len(reads))


if __name__ == "__main__":
    main()
