"""Compare full recounting with built-in tokenizers. Run python -m scripts.context_recount."""

import random
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from pico.compactor import pack_events
from pico.context_engine import ContextEngine
from pico.token_budget import encoding_counter
from scripts.context_density import samples


def run(rows, kind, window, counter, summary=False):
    agent = SimpleNamespace(
        max_new_tokens=768,
        prefix="SYSTEM",
        session={"history": []},
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        redact_text=str,
    )
    engine = ContextEngine(agent, window, counter=counter)
    engine.history.extend(
        {"role": "tool", "name": "search", "content": row[kind]} for row in rows
    )
    if summary:
        allowed = {0, 100}
        text, cursor = pack_events(engine, "header!", engine.events(), "", allowed)
        engine.budget.check(text)
        return text, (cursor, allowed)
    return engine.build("inspect")


def measure(encoding, counter, rows, summary):
    original = encoding.encode_ordinary
    sizes = []

    def record(text):
        sizes.append(len(text.encode()))
        return original(text)

    with patch.object(encoding, "encode_ordinary", record):
        result = run(rows, "base64", 8192, counter, summary)
    times = []
    for _ in range(7):
        start = perf_counter()
        run(rows, "base64", 8192, counter, summary)
        times.append((perf_counter() - start) * 1000)
    print(
        "summary" if summary else "recent",
        len(result[0].encode()),
        sum(sizes),
        round(median(times), 2),
        flush=True,
    )
    return result


def verify_joins(count):
    rng = random.Random(32)
    alphabet = "a9!.[]<>\n\t\r /\u0300\u4e2d\u6587\u3000\u00a0\U0001f600"
    for _ in range(3000):
        left = "".join(rng.choices(alphabet, k=rng.randint(1, 60)))
        left += rng.choice(["\n", "\n\n"])
        right = rng.choice(["[", "Current user request:", "Allowed refs: "])
        right += "".join(rng.choices(alphabet, k=30))
        assert count(left) + count(right) == count(left + right), (left, right)


def main():
    import tiktoken

    rows = list(samples())
    for name in ("o200k_base", "cl100k_base"):
        encoding = tiktoken.get_encoding(name)
        fast = encoding_counter(name)
        verify_joins(fast)

        def full(text, enc=encoding):
            return len(enc.encode_ordinary(text))

        print(name, "final_bytes processed_bytes median_ms")
        for summary in (False, True):
            reference = measure(encoding, full, rows, summary)
            actual = measure(encoding, fast, rows, summary)
            assert actual == reference
            for kind in rows[0]:
                for window in (4096, 8192, 16384):
                    assert run(rows, kind, window, full, summary) == run(
                        rows, kind, window, fast, summary
                    ), (name, kind, window, summary)
            print("24 comparisons passed", flush=True)


if __name__ == "__main__":
    main()
