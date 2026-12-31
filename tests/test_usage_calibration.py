import pytest

from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext
from pico.token_budget import TokenBudget


@pytest.mark.parametrize(
    "usage", ["10", {"count": 10}, True, -1, 1.5, 4097, 10**400, 0, None]
)
def test_invalid_usage_preserves_calibration(usage):
    budget = TokenBudget(4096, 768)
    budget.observe("a" * 100, 20)
    assert budget.scale == 0.85
    budget.observe("a" * 100, usage)
    assert budget.scale == 0.85
    budget.observe("a" * 100, 80)
    assert budget.scale == 1.0


def test_bad_usage_does_not_discard_completed_answer(tmp_path):
    client = FakeModelClient(["<final>first</final>", "<final>second</final>"])
    agent = Pico(
        client,
        WorkspaceContext.build(tmp_path),
        SessionStore(tmp_path / ".pico/sessions"),
    )
    engine = agent.configure_context(16384)
    client.last_completion_metadata = {"input_tokens": "unknown"}
    assert agent.ask("check") == "first"
    assert engine.budget.scale == 1.0
    client.last_completion_metadata = {"input_tokens": 42}
    assert agent.ask("again") == "second"
    assert engine.budget.scale == 0.85
