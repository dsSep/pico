"""Probe the actual handoff payload after capture, clipping and redaction."""

from types import SimpleNamespace

from pico import FakeModelClient
from pico.context_engine import ContextEngine


def probe(name, mode, offset, *, stale=False, ambiguous=False, code=1, adaptive=True):
    snapshot = {}
    history = []
    if mode != "empty":
        history.append({"role": "user", "content": "repair checkout"})
    if mode != "explicit":
        history.append({"role": "user", "content": "continue"})
    agent = SimpleNamespace(
        max_new_tokens=768,
        session={"history": history},
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        session_store=SimpleNamespace(save=lambda _: None),
        redact_text=lambda s: s.replace("PRIVATE", "MASKED"),
        current_task_state=None,
        model_client=FakeModelClient(["{}"]),
        capture_workspace_snapshot=lambda: snapshot,
    )
    engine = ContextEngine(agent, 4096, adaptive_handoff=adaptive)
    if name == "search":
        args = {"pattern": "total"}
        prefix = ""
        needle = "src/cart.py:47:def checkout_total(checkout):"
        filler = "src/lib.py:10:total = 0\n"
    else:
        args = {"command": "pytest"}
        prefix = f"exit_code: {code}\n"
        needle = "AssertionError: checkout total mismatch"
        filler = "module status ok\n"
        if ambiguous:
            prefix += "ERROR other module offline\n"
    body = (
        prefix
        + filler * (offset // len(filler))
        + needle
        + " # PRIVATE\n"
        + filler * ((2100 - offset) // len(filler))
        + "END_OF_LOG"
    )
    event = {
        "role": "tool",
        "name": name,
        "args": args,
        "content": engine.evidence.capture(name, args, body),
    }
    engine.evidence.attach(event)
    history.append(event)
    if stale:
        snapshot["cart.py"] = "modified"
    result = engine.compact()
    (sent,) = agent.model_client.prompts
    engine.budget.check(sent)
    assert "PRIVATE" not in sent
    assert engine.state["cursor"] == 0  # Deliberately invalid reply.
    assert result["sent_until"] == len(history)
    if not stale:
        assert "END_OF_LOG" in sent
    return needle in sent, engine.budget.count(sent)


OFFSETS = (200, 500, 900, 1300, 1700, 2000)


def main():
    for name in ("run_shell", "search"):
        for mode in ("explicit", "inherit", "empty"):
            rows = [probe(name, mode, offset) for offset in OFFSETS]
            print(
                name,
                mode,
                sum(hit for hit, _ in rows),
                len(rows),
                sum(n for _, n in rows),
            )


if __name__ == "__main__":
    main()
