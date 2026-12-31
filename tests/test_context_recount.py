"""Exact packing with punctuation that can absorb the following newline."""

import sys
from types import SimpleNamespace

import pytest

from pico.compactor import pack_events
from pico.token_budget import TokenBudget, encoding_counter
from scripts.context_recount import run


@pytest.fixture
def counters(monkeypatch):
    work = []

    def encode(text):
        work.append(len(text))
        return text.replace("!\n\n", "@").replace("]\n", "@").replace("!\n", "@")

    model = SimpleNamespace(encode_ordinary=encode)
    monkeypatch.setitem(
        sys.modules, "tiktoken", SimpleNamespace(get_encoding=lambda _: model)
    )
    return encoding_counter("cl100k_base"), lambda s: len(encode(s)), work


@pytest.mark.parametrize("window", [2560, 4096, 8192])
def test_recent_matches_full_render(counters, window):
    fast, full, work = counters
    rows = [{"body": "line!\n" * 10 + "!"} for _ in range(90)]
    expected = run(rows, "body", window, full)
    baseline = sum(work)
    work.clear()
    prompt, meta = run(rows, "body", window, fast)
    assert (prompt, meta) == expected
    assert sum(work) < baseline * 0.7
    assert meta["input_estimate"] == full(prompt) <= meta["input_limit"]


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("limit", [1500, 3000, 6000])
def test_summary_matches_full_render(counters, adaptive, limit):
    fast, full, work = counters

    def pack(counter):
        budget = TokenBudget(8192, 768, counter)
        budget.limit = limit
        engine = SimpleNamespace(
            budget=budget,
            adaptive_handoff=adaptive,
            tool_excerpt=lambda i, line, size, focus: line,
        )
        allowed = {0, 11, 999}
        events = [(i, "word" * 20 + "!") for i in range(90)]
        text, cursor = pack_events(engine, "header!", events, "", allowed)
        budget.check(text)
        return text, cursor, allowed

    expected = pack(full)
    baseline = sum(work)
    work.clear()
    assert pack(fast) == expected
    assert sum(work) < baseline * 0.6


def test_reuse_identical_candidates_but_keep_final_check():
    calls = []

    def count(text):
        calls.append(text)
        return len(text.encode())

    rows = [{"body": "hello" * 40} for _ in range(60)]
    prompt, meta = run(rows, "body", 4096, count)
    assert meta["input_estimate"] == len(prompt.encode())
    # One trial with workspace, then the independent final check.
    assert calls.count(prompt) == 2
    assert calls.count(max(calls, key=len)) == 1
