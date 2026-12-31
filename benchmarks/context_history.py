"""Measure repeated prompt construction after compacting user history."""

from statistics import median
from time import perf_counter

from .context_cost import fixture


def replay(count):
    engine = fixture(0, 32768)
    for index in range(count):
        engine.history.extend(
            [
                {
                    "role": "user",
                    "content": f"检查第 {index} 步。Keep API v1.2. Review the module after migration.\n"
                    + "日志核对。" * 10,
                },
                {"role": "assistant", "content": "ok"},
                {"role": "tool", "name": "search", "content": "output"},
            ]
        )
    engine.state["cursor"] = len(engine.history)
    request = "Never touch secrets."
    engine.history.append({"role": "user", "content": request})
    start = perf_counter()
    first = engine.build(request)
    cold = (perf_counter() - start) * 1000
    assert first[1]["constraint_count"] == 2 and "Keep API v1.2." in first[0]
    samples = []
    for _ in range(7):
        start = perf_counter()
        current = engine.build(request)
        samples.append((perf_counter() - start) * 1000)
        assert current == first
    return round(cold, 3), round(median(samples), 3)


if __name__ == "__main__":
    for count in (64, 512, 2048):
        print(count, *replay(count))
