"""Bounded, session-local tool evidence. Never open a model-supplied evidence path."""

import hashlib
import json

from .token_budget import excerpt


def signature(agent, path):
    if path:
        try:
            return hashlib.sha256(agent.path(path).read_bytes()).hexdigest()
        except (OSError, ValueError):
            return None
    snapshot = agent.capture_workspace_snapshot()
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


class Evidence:
    def __init__(self, engine):
        self.engine = engine
        self.agent = engine.agent
        self.pending = None
        self.cache = {}

    def capture(self, name, args, result):
        text = self.agent.redact_text(str(result))
        if name in ("read_file", "patch_file", "write_file", "run_shell"):
            path = args.get("path") if name != "run_shell" else None
            self.pending = {
                "path": path,
                "digest": signature(self.agent, path),
                "body": excerpt(text, 32768),
                "truncated": len(text) > 32768,
            }
        return excerpt(text, 3800)

    def attach(self, event):
        if self.pending:
            event["evidence"] = self.pending
            self.pending = None
        elif event.get("name") == "recover_context":
            ref = event["args"].get("event")
            if type(ref) is int and 0 <= ref < len(self.engine.history):
                event["derived_from"] = ref

    def stale(self, index):
        history = self.engine.history
        if not 0 <= index < len(history):
            return True
        item = history[index]
        ref = item.get("derived_from")
        if ref is not None:
            if not 0 <= ref < index:
                return True
            item = history[ref]
        evidence = item.get("evidence")
        if not evidence:
            return False
        path = evidence["path"]
        if path not in self.cache:
            self.cache[path] = signature(self.agent, path)
        return not self.cache[path] or self.cache[path] != evidence["digest"]

    def validate(self, args):
        ref = args.get("event")
        offset = args.get("offset", 0)
        if type(ref) is not int or not 0 <= ref < len(self.engine.history):
            raise ValueError("unknown event")
        if (
            type(offset) is not int
            or offset < 0
            or "evidence" not in self.engine.history[ref]
        ):
            raise ValueError("invalid evidence or offset")

    def recover(self, args):
        self.validate(args)
        self.cache.clear()
        ref = args["event"]
        if self.stale(ref):
            return f"Stale evidence #{ref}. Read the current file or rerun the check."
        evidence = self.engine.history[ref]["evidence"]
        start = args.get("offset", 0)
        return (
            f"Event #{ref}, stored length {len(evidence['body'])}, truncated={evidence['truncated']}\n"
            + evidence["body"][start : start + 3000]
        )

    def spec(self):
        return {
            "schema": {"event": "int", "offset": "int=0"},
            "risky": False,
            "description": "Recover stored tool output by event number, 3000 characters at a time.",
            "run": self.recover,
        }
