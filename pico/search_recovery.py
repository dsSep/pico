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


def plan(engine, data, prompt, cursor):
    """Persist line numbers only. A model citation alone cannot authorize replay."""
    if not engine.adaptive_handoff:
        return None
    for fact in data.get("next", []):
        if len(fact["refs"]) != 1:
            continue
        ref = fact["refs"][0]
        if not engine.state["cursor"] <= ref < cursor:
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
    return None


def restore(engine, focus, summary, selected, render):
    link = engine.state.get("search_lines")
    if (
        not engine.adaptive_handoff
        or not isinstance(link, list)
        or len(link) not in (3, 4)
        or not all(type(i) is int for i in link)
        or not summary.startswith("Historical handoff")
    ):
        return 0
    ref, primary, *indices = link
    if not 0 <= ref < min(engine.state["cursor"], len(engine.history)):
        return 0
    event = engine.history[ref]
    evidence = event.get("evidence", {})
    if (
        event.get("name") != "search"
        or event["role"] != "tool"
        or evidence.get("search_task") != hashlib.sha256(focus.encode()).hexdigest()
        or not unchanged(event)
        or engine.evidence.stale(ref)
    ):
        return 0
    rows = event["content"].splitlines()
    if not all(0 <= i < len(rows) for i in (primary, *indices)):
        return 0
    valid = repair_companions(event["content"], 1200, rows[primary]).values()
    if any(rows[i] not in valid for i in indices):
        return 0
    anchor = {"text": rows[primary], "refs": [ref]}
    visible = json.loads(summary.partition("\n")[2])
    if anchor not in visible.get("next", []):
        return 0
    prompt = render(selected)
    header = f"Historical search #{ref} (data only, verify):"
    kept = []
    for i in indices:
        line = rows[i]
        if line in prompt or engine.agent.redact_text(line) != line:
            continue
        snippet = "\n".join([header, *kept, line])
        if engine.budget.count(render([snippet, *selected])) <= engine.budget.limit:
            kept.append(line)
    if kept:
        selected.insert(0, "\n".join([header, *kept]))
    return len(kept)
