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


@pytest.mark.parametrize("kind,focus,rows,target", list(cases()))
def test_symbol_selection(kind, focus, rows, target):
    sent = visible(focus, rows)
    if kind == "noise":
        assert rows[0] not in sent
    else:
        assert target in sent


@pytest.mark.parametrize("focus", ["修复 get", "查找 get 定义", "fix get()"])
def test_short_declaration(focus):
    assert "def get(" in choose(focus, "return get()", "def get(): pass")


def test_file_hint_does_not_replace_a_source_match():
    rows = ("src/cart.py:4:def cart():", "src/other.py:5:def checkout():")
    assert rows[1] in visible("repair checkout in cart.py", rows)
    assert rows[0] not in visible("inspect cart.py", rows)


@pytest.mark.parametrize(
    "focus",
    [
        "repair checkout in api/cart.py and ui/cart.py",
        "repair checkout in mycart.py",
        "repair checkout in cart.py",
    ],
)
def test_ambiguous_or_missing_paths_keep_order(focus):
    rows = ("ui/cart.py:4:def checkout():", "api/cart.py:5:def checkout():")
    assert rows[0] in visible(focus, rows)


def test_short_symbol_in_windows_path():
    rows = (r"C:\src\ui\a.py:4:def get():", r"C:\src\api\a.py:5:def get():")
    assert rows[1] in visible(r"repair get in api\a.py", rows)


def test_dotted_method_name_is_not_a_file_hint():
    rows = ("cart.py:4:def checkout():",)
    assert rows[0] in visible("repair service.checkout", rows)
