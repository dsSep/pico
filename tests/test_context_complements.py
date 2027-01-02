"""Check evidence retention after both search cuts and under adversarial inputs."""

import pytest

from pico.log_focus import search_excerpt
from scripts.context_complements import cases, replay


@pytest.mark.parametrize(
    "body,focus,facts", list(cases()), ids=[str(i) for i in range(24)]
)
def test_complementary_search(body, focus, facts):
    sent = replay(body, focus)
    assert all(sent.count(fact) == 1 for fact in facts)


def padded(*lines):
    return (
        "START\n" + "x" * 1800 + "\n" + "\n".join(lines) + "\n" + "z" * 1800 + "\nEND"
    )


PRIMARY = "src/cart.py:4:def checkout(value):"
CALL = "src/view.py:9:return checkout(amount)"
CHECK = "tests/cart.py:7:assert checkout(42) == 41"


@pytest.mark.parametrize(
    "source",
    [
        "# return checkout(amount)",
        "return client.checkout(amount)",
        "return precheckout(amount)",
        'note = "checkout(amount)"',
        "def checkout(amount):",
        "return Checkout(amount)",
    ],
)
def test_skip_non_calls(source):
    noise = "misc.py:12:" + source
    sent = replay(padded(PRIMARY, noise), "repair checkout in src/cart.py")
    assert PRIMARY in sent and noise not in sent


def test_only_repair_requests_expand():
    sent = replay(padded(PRIMARY, CALL, CHECK), "find checkout definition")
    assert PRIMARY in sent and CALL not in sent and CHECK not in sent


def test_tight_budget_never_drops_definition():
    text = padded(PRIMARY, CALL, CHECK)
    sent = search_excerpt(text, 240, "repair checkout")
    assert PRIMARY in sent and sent.startswith("START") and sent.endswith("END")


def test_visible_call_must_survive_adding_assertion():
    text = "x" * 334 + "\n" + CALL + "\n" + padded(PRIMARY, CHECK)
    before = search_excerpt(text, 1200, "find checkout definition")
    assert CALL in before
    sent = search_excerpt(text, 1200, "repair checkout")
    assert PRIMARY in sent and CALL in sent


def test_visible_assertion_must_survive_adding_call():
    text = "x" * 327 + "\n" + CHECK + "\n" + padded(PRIMARY, CALL)
    before = search_excerpt(text, 1200, "find checkout definition")
    assert CHECK in before
    sent = search_excerpt(text, 1200, "repair checkout")
    assert PRIMARY in sent and CHECK in sent


def test_competing_definition_disables_ambiguous_promotion():
    from scripts.context_complements import conflicts

    for body, focus, primary, call in conflicts():
        sent = replay(body, focus)
        assert primary in sent and call not in sent


def test_late_async_definition_outside_candidate_length_still_counts():
    other = "other.py:45:async def checkout(" + "data, " * 50 + "):"
    sent = replay(padded(PRIMARY, CALL, CHECK, other), "repair checkout in src/cart.py")
    assert PRIMARY in sent and CALL not in sent and CHECK not in sent
