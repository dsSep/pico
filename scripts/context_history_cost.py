"""Measure warm full builds after long histories, without a model or network."""

from statistics import median
from time import perf_counter
from types import SimpleNamespace

from pico.context_engine import ContextEngine

OPTIONS = ("port=443", "timeout=347 ms", "api.version=v2", "db=sqlite")


def fixture(size, mode):
    history = [{"role": "user", "content": text} for text in OPTIONS]
    for i in range(size):
        user = i % 4 == 0
        history.append(
            {
                "role": "user" if user else "tool",
                "content": "continue" if user else "ok",
            }
        )
    if mode == "changed":
        history.extend(
            {"role": "user", "content": key.split("=")[0] + "=new"} for key in OPTIONS
        )
    agent = SimpleNamespace(
        max_new_tokens=768,
        prefix="SYSTEM",
        session={"history": history},
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
    )
    engine = ContextEngine(agent, 4096)
    engine.state["cursor"] = len(history)
    if mode != "empty":
        engine.state["summary"] = {
            "decisions": [{"text": text, "refs": [i]} for i, text in enumerate(OPTIONS)]
        }
    return engine


def measure(engine, request):
    result = engine.build(request, auto=True)
    times = []
    for _ in range(11):
        start = perf_counter()
        current = engine.build(request, auto=True)
        times.append((perf_counter() - start) * 1000)
        assert current == result
    return round(median(times), 3)


def cold_build():
    """Trace Python allocations only after constructing the history."""
    import gc
    import tracemalloc

    def case():
        engine = fixture(10000, "stable")
        for i in range(4, 10004, 4):
            engine.history[i]["content"] = f"check policy {i}"
        return engine

    times = []
    for _ in range(9):
        engine = case()
        start = perf_counter()
        engine.build("inspect")
        times.append((perf_counter() - start) * 1000)
    engine = case()
    gc.collect()
    tracemalloc.start()
    try:
        engine.build("inspect")
        gc.collect()
        retained, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print("cold_ms retained_bytes peak_bytes", round(median(times), 3), retained, peak)


def main():
    cold_build()
    print("events mode inspect_ms continue_ms")
    for size in (1000, 10000, 50000):
        for mode in ("empty", "stable", "changed"):
            engine = fixture(size, mode)
            print(
                size,
                mode,
                measure(engine, "inspect"),
                measure(engine, "continue"),
                flush=True,
            )


if __name__ == "__main__":
    main()
