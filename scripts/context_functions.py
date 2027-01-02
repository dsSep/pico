"""Compare full source fingerprinting with a deliberately narrow AST control."""

import ast
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from pico.search_freshness import fingerprint

BASE = """RATE = 2
def checkout(total):
    return price(total)
def price(value):
    return scale(value)
def scale(value):
    return value * RATE
def preview():
    return 10
"""
UNRELATED = {
    "append": BASE + "def notes(): return 3\n",
    "edit": BASE.replace("return 10", "return 11"),
    "remove": BASE.split("def preview")[0],
    "async": BASE + "async def debug(): return 1\n",
    "rename": BASE.replace("preview", "show_preview"),
}
RELEVANT = {
    "target": BASE.replace("price(total)", "price(total + 1)"),
    "direct": BASE.replace("scale(value)", "scale(value + 1)", 1),
    "transitive": BASE.replace("* RATE", "+ RATE"),
    "constant": BASE.replace("RATE = 2", "RATE = 3"),
    "move": "# moved\n" + BASE,
    "cited text": BASE.replace(
        "def checkout(total):", "def checkout(total): # changed"
    ),
    "duplicate": BASE + "def checkout(x): return 7\n",
    "caller": BASE + "def pay(): return checkout(7)\n",
    "decorator": BASE + "@register\ndef notify(): pass\n",
    "default": BASE + "def log(value=send()): pass\n",
    "annotation": BASE + "def log(value: register()): pass\n",
    "binding": BASE + "def price(x): return 0\n",
    "syntax": BASE + "def unfinished(",
}


def target_only(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    return [
        ast.dump(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "checkout"
    ]


def capture(agent, source):
    from pico import search_freshness

    (agent.root / "cart.py").write_text(source, encoding="utf8")
    key = search_freshness.scope("cart.py:2:def checkout(total):", "checkout")
    return fingerprint(agent, symbol=key)


def measure(agent, policy):
    def digest(source):
        return (
            target_only(source) if policy == "target_only" else capture(agent, source)
        )

    baseline = digest(BASE)
    return {
        name: digest(source) != baseline
        for name, source in (UNRELATED | RELEVANT).items()
    }


def main():
    from types import SimpleNamespace

    with TemporaryDirectory() as d:
        agent = SimpleNamespace(root=Path(d))
        for policy in ("target_only", "runtime"):
            rows = measure(agent, policy)
            print(
                policy,
                "false_invalidations",
                sum(rows[k] for k in UNRELATED),
                len(UNRELATED),
                "detected",
                sum(rows[k] for k in RELEVANT),
                len(RELEVANT),
            )
        consumer = agent.root / "view.py"
        hits = 0
        for source in (
            "from cart import checkout, preview\nvalue = checkout(preview())",
            "from cart import preview as render\nvalue = render()",
            "import cart\nvalue = cart.preview()",
        ):
            consumer.write_text(source, encoding="utf8")
            hits += capture(agent, BASE) != capture(agent, UNRELATED["edit"])
        print("external", hits, 3)
        consumer.unlink()
        from pico import search_freshness

        key = search_freshness.scope("cart.py:2:def checkout(total):", "checkout")
        for i in range(24):
            (agent.root / f"module{i}.py").write_text(BASE, encoding="utf8")
        (agent.root / "cart.py").write_text(BASE, encoding="utf8")
        times = []
        for _ in range(11):
            start = perf_counter()
            fingerprint(agent, symbol=key)
            times.append((perf_counter() - start) * 1000)
        print("25_files_median_ms", round(median(times), 2))


if __name__ == "__main__":
    main()
