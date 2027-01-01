"""Regression invariants for the offline 20-step ablation."""

import pytest

from scripts.context_endurance import ARMS, replay, totals


@pytest.mark.parametrize("arm", ARMS)
def test_correct_replies_are_unchanged(arm):
    rows = replay(arm, "faithful", window=32768)
    result = totals(rows)
    assert len(rows) == 20
    assert result["correct"] == 80 and result["wrong"] == 0
    assert result["calls"] == (0 if arm == "window" else 20)


def test_independent_controls_and_rollback():
    assert totals(replay("no_carry", "omit", 8192))["correct"] == 4
    assert totals(replay("no_links", "transfer", 8192))["correct"] < 80
    for arm in ("no_validation", "no_filter"):
        assert totals(replay(arm, "conflict", 8192))["wrong"] == 4
    for scenario in ("omit", "transfer", "conflict"):
        rows = replay("full", scenario, 8192)
        assert all(r["correct"] == 4 and not r["wrong"] for r in rows)
        assert {r["turn"] for r in rows if r["reason"] == "conflicting assignment"} == (
            {4, 9, 14, 19} if scenario == "conflict" else set()
        )
        assert all(r["summary_input"] > 0 and r["action_input"] > 0 for r in rows)


def test_no_gain_retry_preserves_settings_across_twenty_steps():
    rows = replay("full", "omit", 4096, len, 4)
    assert rows[0]["reason"] == "no gain"
    assert rows[1]["fallback"] == 0
    assert [row["correct"] for row in rows] == [4] * 20
    assert all(row["calls"] == 1 for row in rows)
