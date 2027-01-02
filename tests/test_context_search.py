"""The first matching line should not decide between different source roles."""

import pytest

from pico.log_focus import search_excerpt
from scripts.context_search import CALL, COMMENT, DEFINITION, EXAMPLE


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
