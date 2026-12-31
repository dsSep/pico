"""Run beside a checkout's pico package with the fixed test_cross_event fixture."""

import json
from itertools import product
from runpy import run_path


def compare():
    fixture = run_path("tests/test_cross_event.py")
    replay = fixture["replay"]
    groups = [
        ["cache_limit"],
        ["批量大小"],
        ["test_timeout", "queue_size"],
        ["cache_limit", "批量大小"],
    ]
    report = {}
    for slack in [300, 20]:
        passes, shortened, sizes = 0, 0, []
        for keys, auto in product(groups, [True, False]):
            expected, prompt, meta = replay(slack, keys, auto)
            positions = [prompt.find(line) for line in expected]
            passes += int(
                min(positions) >= 0
                and sorted(positions) == positions
                and "BEGIN" in prompt
                and "DONE" in prompt
            )
            shortened += int("b" * 810 not in prompt)
            sizes.append(meta["input_estimate"])
        report[slack] = {
            "passed": passes,
            "shortened": shortened,
            "mean_input": sum(sizes) / len(sizes),
        }
    obsolete = 0
    for guard, slack in product(["success", "hidden_success"], [300, 20]):
        expected, prompt, _ = replay(slack, ["cache_limit"], guard=guard)
        obsolete += int(expected[0] in prompt)
    report["obsolete_recalled"] = obsolete
    for guard in ["stale", "cursor", "counter", "read", "error", "legacy"]:
        fixture["test_no_unsafe_replacement"](guard)
    report["guard_passes"] = 6
    return report


if __name__ == "__main__":
    print(json.dumps(compare()))
