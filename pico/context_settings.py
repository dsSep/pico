"""Verify user settings against transmitted evidence and recover omitted decisions."""

import json
import re

# Keep the grammar narrow. Arbitrary prose can cancel several earlier decisions.
SETTING = re.compile(
    r"([A-Za-z_][A-Za-z0-9_.-]*)[ \t]*=[ \t]*(?:[0-9]+[ \t]+(?:ms|s|MB|GB)|[A-Za-z0-9_.-]+)"
)


def setting_key(text):
    match = SETTING.fullmatch(text.strip())
    return match[1] if match else None


def sent_assignments(engine, events, cursor, prompt):
    """Only trust complete user events that survived clipping and redaction."""
    if not engine.adaptive_handoff:
        return {}
    lines = None
    sent = {}
    for index, line in events:
        if index >= cursor:
            break
        if not 0 <= index < len(engine.history):
            continue
        event = engine.history[index]
        if event["role"] != "user" or "=" not in event["content"]:
            continue
        if lines is None:
            lines = set(prompt.split("\n"))
        if (
            line.endswith("\n" + event["content"])
            and json.dumps([index, line], ensure_ascii=False) in lines
        ):
            sent[index] = event["content"].strip()
    return sent


_TASK_PREFIX = re.compile(
    r"^(?:(?:apply|verify|check|set)\s+(?![\s=])|(?:应用|验证|检查|设置)\s*)",
    re.IGNORECASE,
)


_DURATION = re.compile(r"([0-9]+)[ \t]*(ms|s)")


def milliseconds(value):
    """Normalize integer durations exactly, without float rounding or integer size limits."""
    match = _DURATION.fullmatch(value)
    if not match:
        return None
    digits = match[1] + ("000" if match[2] == "s" else "")
    return digits.lstrip("0") or "0"


def setting_match(text, wording):
    """True for agreement, False for a literal conflict, None if not comparable."""
    key = setting_key(text)
    if key is None:
        return None
    wording = wording.strip()
    body = _TASK_PREFIX.sub("", wording, count=1)
    value = text.partition("=")[2].strip()
    named = "=" in body
    if named:
        if setting_key(body) != key:
            return None
        body = body.partition("=")[2].strip()
    elif body == wording:
        return None
    if body == value:
        return True
    original = milliseconds(value)
    stated = milliseconds(body)
    if original is not None and stated is not None:
        return original == stated
    if named:
        return "".join(body.split()) == "".join(value.split())
    return None


def validate_decision_values(engine, data, previous, sent):
    """Compare literal assignments and task durations backed by one user event."""
    prior = {
        (f["refs"][0], f["text"])
        for f in previous.get("decisions", [])
        if len(f["refs"]) == 1
    }
    prior.update(linked_settings(engine, previous))
    candidates = (
        item
        for field in ("decisions", "goal", "next", "completed")
        for item in data[field]
    )
    for item in candidates:
        if len(item["refs"]) != 1:
            continue
        ref = item["refs"][0]
        if not 0 <= ref < len(engine.history):
            continue
        source = engine.history[ref]
        if source["role"] != "user":
            continue
        original = source["content"].strip()
        if sent.get(ref) != original and (ref, original) not in prior:
            continue
        if setting_match(original, item["text"]) is False:
            raise ValueError("conflicting assignment")


def task_mentions(summary):
    mentions = {}
    for field, items in summary.items():
        for item in items:
            for ref in item["refs"]:
                mentions.setdefault(ref, []).append((field, item))
    return mentions


def covers_setting(mentions, text):
    """A single affirmative task may stand in for a previously verified setting."""
    if len(mentions) != 1:
        return False
    field, item = mentions[0]
    if field not in {"goal", "next", "completed"} or len(item["refs"]) != 1:
        return False
    return setting_match(text, item["text"]) is True


def linked_settings(engine, previous):
    """Recheck links on reload. The checkpoint never stores another copy of the value."""
    links = engine.state.get("setting_links", [])
    if not links:
        return
    mentions = task_mentions(previous)
    for ref, key in links:
        if not 0 <= ref < len(engine.history):
            continue
        event = engine.history[ref]
        text = event["content"].strip()
        if (
            event["role"] == "user"
            and setting_key(text) == key
            and text not in engine.state.get("ignored", [])
            and covers_setting(mentions.get(ref, []), text)
            and engine.agent.redact_text(text) == text
        ):
            yield ref, text


def remember_no_gain(engine, summary, sent):
    """Only keep verbatim settings for the next attempt, never the rejected summary."""
    mentions = task_mentions(summary)
    return {
        ref: text
        for ref, text in sent.items()
        if setting_key(text) is not None
        and text not in engine.state.get("ignored", [])
        and engine.agent.redact_text(text) == text
        and mentions.get(ref) == [("decisions", {"refs": [ref], "text": text})]
    }


def carry_user_fact(engine, summary, before, manual, sent, links):
    """Recover verbatim facts, newest first, without displacing the new summary."""
    previous = engine.state.get("summary", {})
    by_source = {}
    for section in ("decisions", "excluded"):
        for fact in previous.get(section, []):
            if len(fact["refs"]) == 1:
                by_source.setdefault(fact["refs"][0], []).append((section, fact))
    for ref, text in linked_settings(engine, previous):
        by_source.setdefault(ref, []).append(
            ("decisions", {"text": text, "refs": [ref]})
        )
    retry = {
        ref for ref, text in engine.pending_settings.items() if sent.get(ref) == text
    }
    if not by_source and not retry:
        return summary

    citations = task_mentions(summary)
    keys = {setting_key(f["text"]) for f in summary["decisions"]}
    keys.discard(None)
    ignored = set(engine.state.get("ignored", []))
    # Only an unambiguous prior decision establishes a setting. A new
    # assignment must cite its own transmitted event, never the old reference.
    confirmed = set()
    for ref, matches in by_source.items():
        if len(matches) != 1 or not 0 <= ref < min(
            engine.attempt["before_cursor"], len(engine.history)
        ):
            continue
        section, fact = matches[0]
        source = engine.history[ref]
        if (
            section == "decisions"
            and source["role"] == "user"
            and source["content"].strip() == fact["text"]
            and fact["text"] not in ignored
        ):
            name = setting_key(fact["text"])
            if name is not None:
                confirmed.add(name)

    budget = engine.budget
    for index, text, name in engine.recovery_sources(min(by_source.keys() | retry)):
        if name in keys:
            continue
        if name is not None:
            keys.add(name)
        if text in ignored:
            continue
        mentions = citations.get(index)
        matches = by_source.get(index, [])
        updated = (
            engine.attempt["before_cursor"] <= index < engine.attempt["sent_until"]
        )
        if updated:
            if (
                (name not in confirmed and index not in retry)
                or sent.get(index) != text
                or engine.agent.redact_text(text) != text
            ):
                continue
            section, fact = "decisions", {"text": text, "refs": [index]}
        elif len(matches) == 1 and matches[0][1]["text"] == text:
            section, fact = matches[0]
        else:
            continue
        if mentions:
            if (name not in confirmed and index not in retry) or section != "decisions":
                continue
            if covers_setting(mentions, text):
                links.append([index, name])
                continue
            value = text.partition("=")[2].strip()
            if any(
                field not in {"goal", "next", "completed"}
                or "=" in item["text"]
                or value in item["text"]
                for field, item in mentions
            ):
                continue
        candidate = {**summary, section: [*summary[section], fact]}
        size = budget.count(
            json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))
        )
        if size > engine.attempt["summary_limit"]:
            continue
        rendered = engine.summary_text(candidate)
        # On a retry, measure gain on the whole candidate in compact().
        # Otherwise omitting a verified setting could masquerade as savings.
        if (index not in retry and budget.count(rendered) >= before) or (
            not manual
            and budget.count(engine.minimum + "\n\n" + rendered) > budget.limit
        ):
            continue
        if index in retry:
            engine.attempt["recovered_after_no_gain"] = (
                engine.attempt.get("recovered_after_no_gain", 0) + 1
            )
        elif updated:
            engine.attempt["recovered_updates"] = (
                engine.attempt.get("recovered_updates", 0) + 1
            )
        if mentions:
            engine.attempt["recovered_citations"] = (
                engine.attempt.get("recovered_citations", 0) + 1
            )
        engine.attempt["carried_facts"] += 1
        engine.attempt["summary_size"] = size
        summary = candidate
    return summary
