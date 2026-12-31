"""Replay after English calibration. Run python -m scripts.context_density."""

import base64
import random
import string
from types import SimpleNamespace

from pico.context_engine import ContextEngine


def samples():
    rng = random.Random(28)
    for i in range(60):
        blob = rng.randbytes(192)
        yield {
            "english": "Inspect the last failing test and preserve the existing interface. "
            * 5,
            "python": 'def report(value):\n    return {"result": value, "ok": True}\n'
            * 5,
            "chinese": "上一次执行失败，请检查文件编码并保留原来的接口。" * 5,
            "trace": f"ERROR 2026-04-01T12:30:{i:02d}Z worker={i} code=E_{i} /tmp/project/a.py:{i}\n"
            * 5,
            "hex": blob.hex(),
            "base64": base64.b64encode(blob).decode(),
            "mixed": f"请求失败 request_id={blob.hex()[:64]} 状态码=503\n" * 4,
            "ids": " ".join(blob.hex()[j : j + 8] for j in range(0, 384, 8)),
        }


def replay(rows, kind, window, count, exact):
    agent = SimpleNamespace(
        max_new_tokens=768,
        prefix="SYSTEM",
        session={"history": []},
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        redact_text=str,
    )
    engine = ContextEngine(agent, window, counter=count if exact else None)
    for row in rows[:8]:
        text = row["english"]
        engine.budget.observe(text, count(text))
    engine.history.extend(
        {"role": "tool", "name": "search", "content": row[kind]} for row in rows
    )
    prompt, meta = engine.build("inspect")
    return (
        count(prompt),
        engine.budget.limit,
        meta["input_estimate"],
        meta["event_selection"]["recent_count"],
    )


def main():
    import sys

    import tiktoken

    encoding = tiktoken.get_encoding(sys.argv[1] if len(sys.argv) > 1 else "o200k_base")

    def count(text):
        return len(encoding.encode_ordinary(text))

    rows = list(samples())
    print("kind window actual limit estimated retained exact_retained")
    totals = [0, 0, 0, 0]
    for kind in rows[0]:
        for window in (4096, 8192, 16384):
            approx, exact = (
                replay(rows, kind, window, count, mode) for mode in (False, True)
            )
            actual, limit, estimate, recent = approx
            print(kind, window, actual, limit, estimate, recent, exact[3])
            totals[0] += int(actual > limit)
            totals[1] += recent
            totals[2] += int(exact[0] > limit)
            totals[3] += exact[3]
    print("overflows, recent events (estimated then exact)", totals)
    # Keep an independent, digit-free counterexample outside the tuning set.
    rng = random.Random(39)
    for row in rows:
        row["letters"] = "".join(rng.choices(string.ascii_letters, k=256))
    for exact in (False, True):
        print("holdout letters", exact, replay(rows, "letters", 4096, count, exact))


if __name__ == "__main__":
    main()
