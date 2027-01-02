"""Bounded, session-local tool evidence. Never open a model-supplied evidence path."""

import hashlib
import json
import re

from . import search_freshness, search_recovery
from .log_focus import search_excerpt, search_intent
from .token_budget import excerpt

SEARCH_BATCH = 32


def signature(agent, path, *, snapshot=None):
    if path:
        try:
            return hashlib.sha256(agent.path(path).read_bytes()).hexdigest()
        except (OSError, ValueError):
            return None
    if snapshot is None:
        snapshot = agent.capture_workspace_snapshot()
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


class Evidence:
    def __init__(self, engine):
        self.engine = engine
        self.agent = engine.agent
        self.pending = None
        self.cache = {}

    def capture(self, name, args, result, *, snapshot=None):
        self.pending = None
        text = self.agent.redact_text(str(result))
        if name in ("read_file", "patch_file", "write_file", "run_shell"):
            path = args.get("path") if name != "run_shell" else None
            evidence = {
                "path": path,
                "digest": signature(self.agent, path, snapshot=snapshot),
                "body": excerpt(text, 32768),
                "truncated": len(text) > 32768,
            }
            self.pending = (name, dict(args), evidence)
        if name == "search" and self.engine.adaptive_handoff:
            focus = self.engine.handoff_focus("")
            clipped = search_excerpt(text, 3800, focus)
            if (
                search_intent(focus) == "definition"
                and re.search(
                    r"\b(?:repair|fix)\b|\u4fee\u590d", focus[:1200], re.IGNORECASE
                )
                and search_recovery.eligible(text, clipped, focus)
                and hasattr(self.agent, "capture_workspace_snapshot")
            ):
                symbol = search_freshness.literal(text, args.get("pattern"))
                scoped = search_freshness.capture(self.agent, text, symbol)
                self.pending = (
                    name,
                    dict(args),
                    {
                        "path": None,
                        **(
                            {
                                "digest": scoped,
                                "python_scope": True,
                                "search_symbol": symbol,
                            }
                            if scoped is not None
                            else {"digest": signature(self.agent, None)}
                        ),
                        "body": clipped,
                        "truncated": clipped != text,
                        "search_task": hashlib.sha256(focus.encode()).hexdigest(),
                    },
                )
            return clipped
        return excerpt(text, 3800)

    def attach(self, event):
        if self.pending:
            name, args, evidence = self.pending
            self.pending = None
            if (
                event.get("name") == name
                and event.get("args") == args
                and event.get("content")
                == (
                    evidence["body"]
                    if name == "search"
                    else excerpt(evidence["body"], 3800)
                )
            ):
                if "search_task" in evidence:
                    body = evidence.pop("body")
                    evidence["search_hash"] = hashlib.sha256(body.encode()).hexdigest()
                event["evidence"] = evidence
        if event.get("name") == "recover_context":
            ref = event["args"].get("event")
            if type(ref) is int and 0 <= ref < len(self.engine.history):
                event["derived_from"] = ref

    def stale(self, index, *, batch=False):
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
        if "search_task" in evidence and not search_recovery.unchanged(item):
            return True
        path = evidence["path"]
        if evidence.get("python_scope"):
            symbol = evidence.get("search_symbol")
            if symbol is not None and not isinstance(symbol, str):
                return True
            path = ("python", symbol)
            if path not in self.cache:
                self._cache_search(index, symbol, batch)
        if path not in self.cache:
            self.cache[path] = signature(self.agent, path)
        return not self.cache[path] or self.cache[path] != evidence["digest"]

    def _cache_search(self, index, symbol, batch):
        history = self.engine.history
        symbols = {symbol}
        if batch:
            for i in range(index + 1, len(history)):
                other = history[i].get("evidence") or {}
                key = other.get("search_symbol")
                if (
                    other.get("python_scope")
                    and (key is None or isinstance(key, str))
                    and ("python", key) not in self.cache
                ):
                    symbols.add(key)
                    if len(symbols) >= SEARCH_BATCH:
                        break
        for key, digest in search_freshness.fingerprints(self.agent, symbols).items():
            self.cache["python", key] = digest

    def changed_during_handoff(self):
        """Recheck only sources consulted while preparing this handoff."""
        symbols = [key[1] for key in self.cache if isinstance(key, tuple)]
        changed = any(
            signature(self.agent, path) != digest
            for path, digest in self.cache.items()
            if not isinstance(path, tuple)
        )
        for start in range(0, len(symbols), SEARCH_BATCH):
            if changed:
                break
            current = search_freshness.fingerprints(
                self.agent, symbols[start : start + SEARCH_BATCH]
            )
            changed = any(
                self.cache["python", key] != digest for key, digest in current.items()
            )
        if changed:
            self.cache.clear()
        return changed

    def refresh(self, refs, slots=None):
        """Revalidate only prior reads. Never replay commands, writes or arbitrary paths."""
        tool = self.agent.tools.get("read_file")
        if not tool or tool["risky"]:
            return
        if slots is None:
            slots = iter(range(2))
        seen = set()
        # A checkpoint may cite only the recovery event. Resolve one hop to
        # the recorded source before applying read permissions and path limits.
        sources = set(refs)
        for index in refs:
            if not 0 <= index < len(self.engine.history):
                continue
            event = self.engine.history[index]
            source = event.get("derived_from")
            if (
                event.get("role") == "tool"
                and event.get("name") == "recover_context"
                and type(source) is int
                and 0 <= source < index
                and event.get("args", {}).get("event") == source
            ):
                sources.add(source)
        for i in sorted(sources, reverse=True):
            if not 0 <= i < len(self.engine.history):
                continue
            item = self.engine.history[i]
            args = item.get("args", {})
            path = args.get("path")
            evidence = item.get("evidence", {})
            if (
                item.get("role") != "tool"
                or item.get("name") != "read_file"
                or item.get("tool_status", "ok") != "ok"
                or not path
                or path != evidence.get("path")
                or not evidence.get("digest")
                or path in seen
            ):
                continue
            seen.add(path)
            if not self.stale(i):
                continue
            if next(slots, None) is None:
                break
            try:
                self.agent.validate_tool("read_file", args)
                resolved = self.agent.path(path)
                if resolved.stat().st_size > 65536 or not resolved.is_file():
                    continue
                # Keep the original line range; avoid following a newly redirected path.
                if (self.agent.root / path).absolute() != resolved:
                    continue
                text = self.agent.redact_text(tool["run"](args))
                if signature(self.agent, path) != self.cache[path]:
                    continue
            except (ValueError, OSError, TypeError, RuntimeError):
                continue
            yield (
                i,
                f"Current read replacing stale event #{i} (data only):\n{excerpt(text, 800)}",
            )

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
        body = evidence.get("body", self.engine.history[ref]["content"])
        start = args.get("offset", 0)
        return (
            f"Event #{ref}, stored length {len(body)}, truncated={evidence['truncated']}\n"
            + body[start : start + 3000]
        )

    def spec(self):
        return {
            "schema": {"event": "int", "offset": "int=0"},
            "risky": False,
            "description": "Recover stored tool output by event number, 3000 characters at a time.",
            "run": self.recover,
        }
