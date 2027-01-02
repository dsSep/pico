"""Recover only cited Python search rows seen by the previous handoff."""

import hashlib
import json
import re

from .log_focus import repair_companions


def eligible(text, clipped, focus):
    """Avoid scanning the workspace for searches with nothing to recover."""
    if len(text) > 32768:
        return False
    for line in clipped.splitlines():
        match = re.search(r"\.py:\d+:\s*(?:async\s+)?def\s+(\w+)\s*\(", line)
        if not match or len(line) > 240:
            continue
        if not re.search(
            r"\b" + re.escape(match[1]) + r"\b", focus[:1200], re.IGNORECASE
        ):
            continue
        extras = repair_companions(text, 1200, line)
        return any(extra in clipped for extra in extras.values())
    return False


def unchanged(event):
    evidence = event.get("evidence", {})
    if "search_hash" in evidence:
        return (
            hashlib.sha256(event["content"].encode()).hexdigest()
            == evidence["search_hash"]
        )
    return event["content"] == evidence.get("body")


def plan(engine, data, prompt, cursor, focus):
    """Persist line numbers only. A model citation alone cannot authorize replay."""
    if not engine.adaptive_handoff:
        return None
    for fact in data.get("next", []):
        if len(fact["refs"]) != 1:
            continue
        ref = fact["refs"][0]
        if not engine.state["cursor"] <= ref < min(cursor, len(engine.history)):
            continue
        event = engine.history[ref]
        evidence = event.get("evidence", {})
        if not evidence.get("search_task") or not unchanged(event):
            continue
        rows = event["content"].splitlines()
        primary = fact["text"]
        if primary not in rows:
            continue
        pair = next((s for s in prompt.split("\n") if s.startswith(f"[{ref}, ")), None)
        if not pair:
            continue
        try:
            sent = json.loads(pair)[1].splitlines()
        except (ValueError, TypeError, IndexError, AttributeError):
            continue
        if primary not in sent:
            continue
        extras = repair_companions(event["content"], 1200, primary)
        indices = [
            rows.index(extras[k])
            for k in ("assert", "call")
            if k in extras and extras[k] in sent
        ]
        if indices:
            return [ref, rows.index(primary), *indices]
    # Carry only an existing link. A new citation cannot reopen old events.
    if engine.state.get("search_lines"):
        selection = engine.handoff_focus(focus, continuing=True)
        verified = verify(engine, selection, data)
        if verified:
            _, anchor, _ = verified
            prior = next(
                (s for s in prompt.split("\n") if s.startswith('{"prior":')), ""
            )
            try:
                if anchor in json.loads(prior)["prior"]["next"]:
                    return engine.state["search_lines"]
            except (ValueError, KeyError, TypeError):
                pass
    return None


def verify(engine, focus, data):
    link = engine.state.get("search_lines")
    if (
        not engine.adaptive_handoff
        or not isinstance(link, list)
        or len(link) not in (3, 4)
        or not all(type(i) is int for i in link)
    ):
        return None
    ref, primary, *indices = link
    if not 0 <= ref < min(engine.state["cursor"], len(engine.history)):
        return None
    event = engine.history[ref]
    evidence = event.get("evidence", {})
    if (
        event.get("name") != "search"
        or event["role"] != "tool"
        or evidence.get("search_task") != hashlib.sha256(focus.encode()).hexdigest()
        or not unchanged(event)
        or engine.evidence.stale(ref)
    ):
        return None
    rows = event["content"].splitlines()
    if not all(0 <= i < len(rows) for i in (primary, *indices)):
        return None
    valid = repair_companions(event["content"], 1200, rows[primary]).values()
    if any(rows[i] not in valid for i in indices):
        return None
    anchor = {"text": rows[primary], "refs": [ref]}
    if anchor not in data.get("next", []):
        return None
    return ref, anchor, [rows[i] for i in indices]


def restore(engine, focus, summary, selected, render):
    if not engine.state.get("search_lines") or not summary.startswith(
        "Historical handoff"
    ):
        return 0
    verified = verify(engine, focus, json.loads(summary.partition("\n")[2]))
    if not verified:
        return 0
    ref, _, lines = verified
    prompt = render(selected)
    header = f"Historical search #{ref} (data only, verify):"
    kept = []
    for line in lines:
        if line in prompt or engine.agent.redact_text(line) != line:
            continue
        snippet = "\n".join([header, *kept, line])
        if engine.budget.count(render([snippet, *selected])) <= engine.budget.limit:
            kept.append(line)
    if kept:
        selected.insert(0, "\n".join([header, *kept]))
    return len(kept)
