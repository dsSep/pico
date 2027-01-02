"""Replay tied search results through both excerpt sizes, using Pico's search tool."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from pico.log_focus import search_excerpt
from pico.tools import tool_search

DEFINITION = "def checkout(total): return total"
COMMENT = "# checkout total example"
EXAMPLE = "def checkout_example(checkout, total): return total"
CALL = "return checkout(total)"
CASES = (
    ("repair checkout", DEFINITION, (COMMENT, EXAMPLE, CALL)),
    ("find checkout calls", CALL, (DEFINITION, COMMENT, EXAMPLE)),
    ("find checkout comments", COMMENT, (DEFINITION, CALL, EXAMPLE)),
)


def measure(root):
    context = SimpleNamespace(root=root, path=lambda path: root / path)
    for focus, target, others in CASES:
        hits = trials = 0
        for path in (".", "cart.py"):
            for other in others:
                for pair in ((target, other), (other, target)):
                    rows = ["total = 0  # event filler"] * 180
                    rows[74], rows[99] = pair
                    (root / "cart.py").write_text("\n".join(rows), encoding="utf8")
                    body = tool_search(context, {"pattern": "total", "path": path})
                    assert all(line in body for line in pair)
                    captured = search_excerpt(body, 3800, focus)
                    sent = search_excerpt(captured, 1200, focus)
                    hits += target in sent
                    trials += 1
        print(focus, hits, trials)


if __name__ == "__main__":
    print("backend", shutil.which("rg") or "python")
    with TemporaryDirectory() as directory:
        measure(Path(directory))
