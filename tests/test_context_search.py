"""The first matching line should not decide between different source roles."""

import pytest

from pico.log_focus import search_excerpt
from scripts.context_search import CALL, COMMENT, DEFINITION, EXAMPLE
from scripts.context_symbols import cases, visible


def choose(focus, first, second):
    text = "x" * 1500 + f"\na.py:4:{first}\na.py:9:{second}\n" + "z" * 2100
    return search_excerpt(text, 1200, focus)


@pytest.mark.parametrize("other", [COMMENT, EXAMPLE, CALL])
@pytest.mark.parametrize(
    "focus", ["repair checkout", "修复 checkout", "find checkout definition"]
)
def test_definition(focus, other):
    assert DEFINITION in choose(focus, other, DEFINITION)


def test_stronger_match_and_neutral_requests_keep_their_priority():
    assert CALL in choose("inspect checkout", CALL, DEFINITION)
    assert COMMENT in choose("repair checkout total example", COMMENT, DEFINITION)


@pytest.mark.parametrize(
    "focus", ["find checkout calls", "修复 checkout 调用", "checkout callers"]
)
@pytest.mark.parametrize(
    "other",
    [
        COMMENT,
        DEFINITION,
        EXAMPLE,
        'text = "checkout(total)"',
        "x = 0 # checkout(total)",
    ],
)
def test_calls(focus, other):
    assert CALL in choose(focus, other, CALL)


@pytest.mark.parametrize("focus", ["find checkout comments", "修复 checkout 注释"])
def test_comments(focus):
    assert COMMENT in choose(focus, DEFINITION, COMMENT)


def test_conflicting_intents_do_not_reorder_ties():
    assert DEFINITION in choose("checkout calls and comments", DEFINITION, COMMENT)


@pytest.mark.parametrize(
    "kind,focus,rows,target", [c for c in cases() if c[0] != "path"]
)
def test_symbol_selection(kind, focus, rows, target):
    sent = visible(focus, rows)
    if kind == "noise":
        assert rows[0] not in sent
    else:
        assert target in sent


@pytest.mark.parametrize("focus", ["修复 get", "查找 get 定义", "fix get()"])
def test_short_declaration(focus):
    assert "def get(" in choose(focus, "return get()", "def get(): pass")
