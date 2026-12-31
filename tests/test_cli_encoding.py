"""CLI wiring without networking or a mandatory tokenizer installation."""

import sys
from unittest.mock import Mock

import pytest

from pico import cli

ARGS = ["--context-window", "4096", "--context-encoding", "o200k_base", "inspect"]


@pytest.fixture
def agent(monkeypatch):
    build = Mock()
    monkeypatch.setattr(cli, "build_agent", build)
    monkeypatch.setattr(cli, "build_welcome", Mock(return_value="hello"))
    return build


def test_missing_window(agent, capsys):
    assert cli.main(ARGS[2:]) == 2
    assert "requires --context-window" in capsys.readouterr().err
    agent.assert_not_called()


def test_missing_optional_dependency(agent, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    assert cli.main(ARGS) == 2
    assert "pip install tiktoken" in capsys.readouterr().err
    agent.assert_not_called()
    assert cli.main(ARGS[:2] + ["inspect"]) == 0
    assert agent.return_value.configure_context.call_args.kwargs["counter"] is None


def test_uncached_offline_encoding(agent, monkeypatch, capsys):
    module = Mock()
    module.get_encoding.side_effect = OSError("private path")
    monkeypatch.setitem(sys.modules, "tiktoken", module)
    assert cli.main(ARGS) == 2
    err = capsys.readouterr().err
    assert "vocabulary cache" in err and "private path" not in err
    agent.assert_not_called()


@pytest.mark.parametrize("name", ["o200k_base", "cl100k_base"])
def test_explicit_encoding_counts_ordinary_text(agent, monkeypatch, name):
    module = Mock()
    encode = module.get_encoding.return_value.encode_ordinary
    encode.return_value = [1, 2, 3]
    monkeypatch.setitem(sys.modules, "tiktoken", module)
    assert cli.main([*ARGS[:3], name, "inspect"]) == 0
    module.get_encoding.assert_called_once_with(name)
    counter = agent.return_value.configure_context.call_args.kwargs["counter"]
    assert counter("<|endoftext|>") == 3
    encode.assert_called_once_with("<|endoftext|>")
