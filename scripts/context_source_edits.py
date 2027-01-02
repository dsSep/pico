"""Replay Python changes against one captured search. No source is executed."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.context_freshness import check, fixture

UNRELATED = (
    ("view.py", "\n# unrelated notes"),
    ("cart.py", "\n\n# follow up\n"),
    ("other.py", "\n# checkout"),
    ("other.py", "\nvalue = 2  # checkout(1)"),
    ("other.py", "\ndef checkout_preview(): pass"),
    ("other.py", "\nprecheckout = 1"),
    ("other.py", "\ncheckout2 = 1"),
)
RELEVANT = (
    ("view.py", "\nresult = checkout(3)"),
    ("view.py", " # changed cited line"),
    ("cart.py", "\ncheckout = None"),
    ("other.py", "\ndef checkout(x): return x"),
    ("other.py", "\nvalue = CHECKOUT(1)"),
    ("other.py", "\nfrom cart import checkout as pay"),
    ("other.py", '\nvalue = getattr(cart, "checkout")'),
    ("other.py", '\nvalue = "# checkout"'),
    ("other.py", '\nvalue = f"{checkout(3)}"'),
    ("other.py", "\ncheckout("),
)


def replay(root):
    engine = fixture(root)
    for relevant, edits in ((False, UNRELATED), (True, RELEVANT)):
        for name, suffix in edits:
            path = root / name
            original = path.read_bytes()
            try:
                path.write_bytes(original + suffix.encode())
                yield relevant, check(engine)
            finally:
                path.write_bytes(original)


def compare_parsers():
    """Time only local parsing. AST construction excludes matching and line validation."""
    import ast
    import io
    import tokenize

    from pico.search_freshness import source_view

    def tokens(data):
        for _ in tokenize.generate_tokens(io.StringIO(data.decode()).readline):
            pass

    for label, data in (
        ("plain", b"x = 123  # checkout\n" * 160),
        ("quoted", b'x = "#123"  # checkout\n' * 160),
    ):
        for method in (tokens, ast.parse, source_view):
            samples = []
            for _ in range(7):
                start = perf_counter()
                for _ in range(24):
                    method(data)
                samples.append((perf_counter() - start) * 1000)
            print(label, method.__name__, round(median(samples), 2))


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        results = list(replay(root))
        for expected in (False, True):
            rows = [actual for wanted, actual in results if wanted == expected]
            print(
                "invalidated" if expected else "false_invalidations",
                sum(rows),
                len(rows),
            )
        engine = fixture(root)
        for i in range(24):
            (root / f"extra{i}.py").write_text(
                "x = 123  # checkout\n" * 160, encoding="utf8"
            )
        samples = []
        for _ in range(7):
            start = perf_counter()
            check(engine)
            samples.append((perf_counter() - start) * 1000)
        print("comment_heavy_median_ms", round(median(samples), 2))


if __name__ == "__main__":
    main()
    compare_parsers()
