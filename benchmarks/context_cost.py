"""Offline replay of the two input builders. Run as python -m benchmarks.context_cost."""

import argparse
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from pico.context_engine import ContextEngine


def fixture(n, window):
    history = [
        {
            "role": "tool",
            "name": "search",
            "args": {"query": "timeout_ms"},
            "content": f"模块 {i}: retry after {i % 60} seconds. " + "a" * 26,
        }
        for i in range(n)
    ]
    return ContextEngine(
        SimpleNamespace(
            max_new_tokens=768,
            prefix="SYSTEM",
            session={"history": history},
            workspace=SimpleNamespace(project_docs={}),
            feature_enabled=lambda _: False,
            model_client=SimpleNamespace(complete=lambda prompt, limit: "{}"),
            redact_text=str,
        ),
        window,
    )


def benchmark(n, action, window):
    engine = fixture(n, window)
    call = engine.compact if action == "handoff" else lambda: engine.build("continue")
    first = call()
    if action == "handoff":
        # An invalid fixed response keeps the cursor identical across replays.
        assert first["reason"] == "missing field"
    else:
        assert first[1]["input_estimate"] <= engine.budget.limit
    samples = []
    for _ in range(5):
        start = perf_counter()
        call()
        samples.append((perf_counter() - start) * 1000)
    return round(median(samples), 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=524288)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                action: {n: benchmark(n, action, args.window) for n in (128, 512, 2048)}
                for action in ("window", "handoff")
            }
        )
    )
