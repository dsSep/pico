"""Exact packing with punctuation that can absorb the following newline."""

import sys
from types import SimpleNamespace

import pytest

from pico.token_budget import encoding_counter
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
