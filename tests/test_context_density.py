"""Regression checks for density shifts in tool history and summary payloads."""

from types import SimpleNamespace

import pytest

from pico.compactor import pack_events
from pico.token_budget import TokenBudget
from scripts.context_density import replay, samples


def test_switch_from_english_to_encoded_output():
    # English calibration followed by the same 60 Base64 outputs as the offline replay.
    rows = list(samples())
    _, limit, estimate, recent = replay(
        rows, "base64", 4096, lambda text: len(text.encode()) // 5, False
    )
    assert 14 <= recent <= 16
    assert estimate <= limit


@pytest.mark.parametrize("window", [4096, 8192])
@pytest.mark.parametrize("kind", ["trace", "base64", "ids", "mixed", "english"])
def test_history_matches_full_render(kind, window):
    rows = list(samples())
    budget = TokenBudget(window, 768)
    for row in rows[:8]:
        budget.observe(row["english"], 60)

    def count(text):
        return 60 if text == rows[0]["english"] else budget.count(text)

    fast = replay(rows, kind, window, count, False)
    full = replay(rows, kind, window, count, True)
    assert fast == full
    assert fast[0] == fast[2] <= fast[1]


def test_summary_reference_list_matches_full_render():
    budget = TokenBudget(4096, 768)
    budget.scale = 0.35
    events = [(i + 9995, row["mixed"]) for i, row in enumerate(samples())]
    engine = SimpleNamespace(
        budget=budget,
        adaptive_handoff=True,
        tool_excerpt=lambda i, line, size, focus: line,
    )
    result = pack_events(engine, "test_1234", events, "", {10015})
    assert budget.count(result[0]) <= budget.limit
    engine.budget = TokenBudget(4096, 768, counter=budget.count)
    assert pack_events(engine, "test_1234", events, "", {10015}) == result
