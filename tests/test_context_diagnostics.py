"""Check original positions, task inheritance, and no-focus controls."""

import pytest

from scripts.context_diagnostics import LONG_OFFSETS, OFFSETS, probe


@pytest.mark.parametrize("name", ["search", "run_shell"])
@pytest.mark.parametrize("mode", ["explicit", "inherit"])
@pytest.mark.parametrize("offset", OFFSETS)
def test_visible_in_handoff(name, mode, offset):
    assert probe(name, mode, offset)[0]


def test_search_does_not_guess_without_a_task():
    assert not probe("search", "empty", 900)[0]


def test_search_matches_content_not_paths_or_unrelated_text():
    from pico.log_focus import search_excerpt
    from pico.token_budget import excerpt

    text = "a" * 800 + "\ncheckout.py:20:other()\ncheckout\n" + "z" * 1100
    assert search_excerpt(text, 1200, "checkout") == excerpt(text, 1200)
    for prefix in ("40:", r"C:\project\lib.py:40:"):
        target = prefix + "checkout(total)"
        body = text.replace("other()", "other()\n" + target)
        assert target in search_excerpt(body, 1200, "checkout")


@pytest.mark.parametrize("offset", OFFSETS)
def test_single_failure_without_a_task(offset):
    assert probe("run_shell", "empty", offset)[0]


def test_single_failure_survives_both_clipping_stages():
    assert probe("run_shell", "empty", 4000, length=8000)[0]


@pytest.mark.parametrize("options", [{"code": 0}, {"ambiguous": True}, {"stale": True}])
def test_no_guessing_on_success_ambiguity_or_stale_capture(options):
    assert not probe("run_shell", "empty", 900, **options)[0]


@pytest.mark.parametrize("mode", ["explicit", "inherit"])
@pytest.mark.parametrize("offset", LONG_OFFSETS)
def test_search_survives_first_capture(mode, offset):
    assert probe("search", mode, offset, length=8000)[0]


def test_search_capture_limits():
    assert not probe("search", "empty", 4000, length=8000)[0]
    assert probe("search", "explicit", 4000, length=40000)[0]
    assert not probe("search", "explicit", 35000, length=40000)[0]
