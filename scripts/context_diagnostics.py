"""Probe the actual handoff payload after capture, clipping and redaction."""

from types import SimpleNamespace

from pico import FakeModelClient
from pico.context_engine import ContextEngine


def probe(name, mode, offset, *, stale=False, ambiguous=False, code=1, length=2100):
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
    engine = ContextEngine(agent, 4096)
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
        + filler * ((length - offset) // len(filler))
        + "END_OF_LOG"
    )
    event = {
        "role": "tool",
        "name": name,
        "args": args,
        "content": engine.evidence.capture(name, args, body),
    }
    if name == "run_shell":
        event["tool_status"] = "error" if code else "ok"
    engine.evidence.attach(event)
    history.append(event)
    if stale:
        snapshot["cart.py"] = "modified"
    result = engine.compact()
    (sent,) = agent.model_client.prompts
    engine.budget.check(sent)
    assert "PRIVATE" not in sent and "PRIVATE" not in event["content"]
    assert engine.state["cursor"] == 0  # Deliberately invalid reply.
    assert result["sent_until"] == len(history)
    if not stale:
        assert "END_OF_LOG" in sent
    return needle in sent, engine.budget.count(sent)


OFFSETS = (200, 500, 900, 1300, 1700, 2000)
LONG_OFFSETS = (200, 1800, 2600, 4000, 5000, 7400)


def main():
    all_rows = []
    for name, length, offsets in (
        ("run_shell", 2100, OFFSETS),
        ("search", 2100, OFFSETS),
        ("search", 8000, LONG_OFFSETS),
    ):
        for mode in ("explicit", "inherit", "empty"):
            rows = [probe(name, mode, offset, length=length) for offset in offsets]
            all_rows.extend(rows)
            print(
                name,
                length,
                mode,
                sum(hit for hit, _ in rows),
                len(rows),
                sum(n for _, n in rows),
            )

    print(
        "ALL",
        sum(hit for hit, _ in all_rows),
        len(all_rows),
        sum(n for _, n in all_rows),
    )


if __name__ == "__main__":
    main()
