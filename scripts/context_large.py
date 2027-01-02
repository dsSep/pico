"""Replay cold, warm, and edited Python evidence on disposable source trees."""

import ast
import os
import tracemalloc
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from pico.search_freshness import fingerprint
from scripts.context_functions import BASE


def populate(root, mib):
    for i in range(mib * 16):
        prefix = f"# shard {i}\n".encode()
        (root / f"extra{i}.py").write_bytes(
            prefix + b"# " + b"x" * (65536 - len(prefix) - 3) + b"\n"
        )
    for i in range(8):
        (root / f"cart{i}.py").write_text(
            BASE.replace("preview", f"preview_{i:03}"), encoding="utf8"
        )
    return SimpleNamespace(root=root)


def inspect(agent):
    return fingerprint(agent, symbol="function:checkout")


def observe(agent):
    reads = parses = 0
    read, parse = Path.read_bytes, ast.parse

    def count_read(path):
        nonlocal reads
        reads += 1
        return read(path)

    def count_parse(*args, **kwargs):
        nonlocal parses
        parses += 1
        return parse(*args, **kwargs)

    with (
        patch.object(Path, "read_bytes", count_read),
        patch.object(ast, "parse", count_parse),
    ):
        result = inspect(agent)
    assert result
    return result, reads, parses


def edits(agent):
    root = agent.root
    base = inspect(agent)
    path = root / "cart0.py"
    raw = path.read_bytes()
    info = path.stat()
    path.write_bytes(raw.replace(b"return 10", b"return 11"))
    kept = inspect(agent) == base
    path.write_bytes(raw.replace(b"value * RATE", b"value + RATE"))
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    changed, reads, parses = observe(agent)
    path.write_bytes(raw)
    other = root / "consumer.py"
    other.write_text("from cart0 import preview_000", encoding="utf8")
    referenced = inspect(agent) != base
    other.unlink()
    return kept, changed != base, referenced, inspect(agent) == base, reads, parses


def main():
    for mib in (1, 3):
        with TemporaryDirectory() as d:
            agent = populate(Path(d), mib)
            cold_times = []
            for _ in range(5):
                start = perf_counter()
                assert inspect(SimpleNamespace(root=agent.root))
                cold_times.append((perf_counter() - start) * 1000)
            tracemalloc.start()
            try:
                base, reads, parses = observe(agent)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            warm, r, p = observe(agent)
            assert base == warm
            times = []
            for _ in range(7):
                start = perf_counter()
                assert inspect(agent) == base
                times.append((perf_counter() - start) * 1000)
            print(
                mib,
                "MiB peak_KiB",
                round(peak / 1024),
                "cold",
                reads,
                parses,
                "warm",
                r,
                p,
                "cold_ms",
                round(median(cold_times), 2),
                "warm_ms",
                round(median(times), 2),
                "edits",
                *edits(agent),
            )


if __name__ == "__main__":
    main()
