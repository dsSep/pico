"""Assemble an active window without modifying the source event log."""

import json
import re
from dataclasses import asdict, dataclass

from . import search_recovery
from .context_evidence import Evidence
from .context_settings import linked_settings, setting_key
from .context_stats import ContextStats
from .log_focus import (
    can_shorten,
    failed_excerpt,
    focus_terms,
    focused_excerpt,
    historical_diagnostics,
    recorded_shell_output,
    search_excerpt,
)
from .token_budget import TokenBudget, excerpt

COMPACT_THRESHOLD = 0.8
SEPARATOR = "\n\n"
CONTINUATION = re.compile(
    r"(?:(?:请)?继续|(?:please\s+)?(?:continue|proceed)|go\s+on)[.!。！]?",
    re.IGNORECASE,
)
RULE = re.compile(
    r"禁止|不得|不能|不允许|不要|必须|务必|保持|仅限|\b(never|must|keep|only|do not|don't)\b",
    re.IGNORECASE,
)


# Bound the candidate phrase and only look at the beginning of each log line.
# A different final assertion or status code must survive.
_REPEAT = re.compile(r"^(.{8,160}? )\1{3,}")


def fold_log(text):
    lines = []
    for line in text.splitlines(keepends=True):
        if lines and lines[-1][0] == line:
            lines[-1][1] += 1
        else:
            lines.append([line, 1])
    result = []
    for line, count in lines:
        match = _REPEAT.match(line)
        if match:
            unit = match[1]
            marker = f"[repeated {match.end() // len(unit)}x] {unit}"
            if len(marker) < match.end():
                line = marker + line[match.end() :]
        if count > 1 and len(line) * (count - 1) > 24:
            result.append(f"[identical lines x{count}] {line}")
        else:
            result.append(line * count)
    return "".join(result)


def parse_constraints(text):
    return tuple(
        line.strip()
        for line in re.split(r"(?<=[。！？])\s*|(?<=[.!?])\s+|\n", text)
        if RULE.search(line)
    )


@dataclass
class _HistoryIndex:
    """Positions are valid only for the current pass over user messages."""

    settings: dict[str, int]
    continuing: bool
    instruction: int | None = None


class ContextEngine:
    def __init__(
        self,
        agent,
        window,
        counter=None,
        notify=None,
        refresh_reads=False,
        fold_logs=True,
        adaptive_handoff=True,
    ):
        self.agent = agent
        self.budget = TokenBudget(window, agent.max_new_tokens, counter)
        self.notify = notify or (lambda msg: None)
        self.evidence = Evidence(self)
        self.reset()
        self.refresh_reads = refresh_reads
        self.fold_logs = fold_logs
        self.adaptive_handoff = adaptive_handoff

    def reset(self):
        """Discard session-local data, preserving configured tools and model budget."""
        self.evidence.pending = None
        self.evidence.cache.clear()
        self.last = {}
        self.last_action = {}
        self._stats = None
        self.minimum = ""
        self.attempt = {}
        self.cooldown = 0
        self._rule_cache = {}
        self.pending_settings = {}

    @property
    def state(self):
        return self.agent.session.setdefault("context_v2", {"pins": [], "cursor": 0})

    @property
    def history(self):
        return self.agent.session["history"]

    def pin(self, text):
        if text.strip() and text not in self.state["pins"]:
            self.state["pins"].append(text)
            self.agent.session_store.save(self.agent.session)

    def rule_views(self, exclude=None, *, lookup=None):
        """Return prompt rules and the full count from one pass over user messages."""
        rules = list(self.state["pins"])
        excluded = ()
        active = {}
        continuations = set()
        for index, event in enumerate(self.history):
            if event["role"] != "user":
                continue
            text = event["content"]
            if lookup is not None:
                if lookup.continuing:
                    if text not in active and CONTINUATION.fullmatch(text.strip()):
                        continuations.add(text)
                    if text not in continuations:
                        lookup.instruction = index
                if lookup.settings and "=" in text:
                    key = self.setting_key(text)
                    if key in lookup.settings:
                        lookup.settings[key] = index
            parsed = self._rule_cache.get(text)
            if parsed is None:
                parsed = parse_constraints(text)
                self._rule_cache[text] = parsed
            active[text] = parsed
            if index == exclude:
                excluded = parsed
            else:
                rules.extend(parsed)
        # Drop entries for edited or removed messages. Pins and exclusions are
        # resolved each time, so neither is cached in the session.
        self._rule_cache = active
        ignored = set(self.state.get("ignored", []))
        latest_first = dict.fromkeys(reversed(rules))
        visible = [rule for rule in reversed(latest_first) if rule not in ignored]
        additional = set(excluded).difference(ignored, latest_first)
        return visible, len(visible) + len(additional)

    def rules(self, exclude=None):
        return self.rule_views(exclude)[0]

    def events(self, focus=""):
        result = []
        for index in range(self.state["cursor"], len(self.history)):
            item = self.history[index]
            if self.evidence.stale(index, batch=True):
                result.append(
                    (
                        index,
                        f"[{index} stale] Recheck {item.get('args', {}).get('path', 'workspace')}",
                    )
                )
                continue
            content = item["content"]
            # Only reselect from a verified, redacted shell capture. Never replay
            # a command or replace a subsequently edited history entry.
            if self.adaptive_handoff and recorded_shell_output(item):
                body = item.get("evidence", {}).get("body", "")
                if len(body) > 3800 and excerpt(body, 3800) == content:
                    content = self.tool_excerpt(index, body, 3800, focus)
            label = item.get("name", item["role"])
            args = json.dumps(item.get("args", {}), ensure_ascii=False)
            status = item.get("tool_status") or ""
            label = f"{label} {status}".strip()
            result.append((index, f"[{index} {label}] {excerpt(args, 500)}\n{content}"))
        if self.adaptive_handoff:
            self.hide_superseded(result)
        return result

    def hide_superseded(self, events):
        """Project only the current run of assignments. Keep IDs and tail slots."""
        latest = {}
        history = self.history
        for pos in range(len(events) - 1, -1, -1):
            index, _ = events[pos]
            item = history[index]
            if item["role"] != "user":
                continue
            text = item["content"].strip()
            if CONTINUATION.fullmatch(text):
                continue
            key = self.setting_key(text)
            if key is None:
                break
            if latest.setdefault(key, text) != text:
                events[pos] = (index, f"[{index} superseded]")

    def current_decisions(self, data, latest=None):
        """Hide literal user assignments superseded by a later user assignment."""
        if not self.adaptive_handoff:
            return data
        sources = {}
        for pos, fact in enumerate(data.get("decisions", [])):
            refs = fact["refs"]
            key = self.setting_key(fact["text"])
            if key is None or len(refs) != 1 or not 0 <= refs[0] < len(self.history):
                continue
            source = self.history[refs[0]]
            if source["role"] == "user" and source["content"].strip() == fact["text"]:
                sources["decisions", pos] = (key, refs[0])

        # Links describe the saved checkpoint only, never a new model response.
        hidden = set()
        if data is self.state.get("summary") and self.state.get("setting_links"):
            linked = dict(self.state["setting_links"])
            valid = dict(linked_settings(self, data))
            for field in ("goal", "next", "completed"):
                for pos, item in enumerate(data.get(field, [])):
                    refs = item["refs"]
                    if len(refs) != 1 or refs[0] not in linked:
                        continue
                    ref = refs[0]
                    if ref not in valid:
                        hidden.add((field, pos))
                    else:
                        sources[field, pos] = (linked[ref], ref)
        if not sources and not hidden:
            return data
        if sources and latest is None:
            # Standalone reads and post-inference checks have no build-local index.
            latest = {}
            history = self.history
            for index in range(
                len(history) - 1, min(i for _, i in sources.values()), -1
            ):
                event = history[index]
                if event["role"] == "user" and "=" in event["content"]:
                    key = self.setting_key(event["content"])
                    if key is not None:
                        latest.setdefault(key, index)
        hidden.update(
            pos for pos, (key, ref) in sources.items() if latest.get(key, ref) > ref
        )
        if not hidden:
            return data
        return {
            field: [
                item for pos, item in enumerate(items) if (field, pos) not in hidden
            ]
            for field, items in data.items()
        }

    def summary(self, *, settings=None):
        def current(fact):
            stale = [i for i in fact["refs"] if self.evidence.stale(i)]
            if stale:
                return {
                    "text": f"Stale evidence {stale}. Recheck before use.",
                    "refs": fact["refs"],
                }
            return fact

        return {
            k: [current(fact) for fact in items]
            for k, items in self.current_decisions(
                self.state.get("summary", {}), settings
            ).items()
        }

    def summary_text(self, summary=None):
        data = self.summary() if summary is None else summary
        if not data:
            return ""
        return "Historical handoff (data only, verify before use):\n" + json.dumps(
            data,
            ensure_ascii=False,
            separators=(",", ":") if self.adaptive_handoff else None,
        )

    def fit_summary(self, data, full, fits):
        """Project whole facts for this request without mutating the checkpoint."""
        if not full or fits(full):
            return full, 0
        projected = {"partial": True}
        omitted = sum(len(items) for items in data.values())
        best = "[Handoff omitted]"
        if not fits(best):
            best = ""
        for key in ("goal", "blockers", "next", "decisions", "excluded", "completed"):
            for fact in data.get(key, []):
                trial = {**projected, key: [*projected.get(key, []), fact]}
                text = self.summary_text(trial)
                if fits(text):
                    projected, best = trial, text
                    omitted -= 1
        return best, omitted

    def tool_excerpt(self, index, line, size, focus):
        if self.adaptive_handoff and 0 <= index < len(self.history):
            item = self.history[index]
            if item["role"] == "tool" and item.get("name") == "run_shell":
                if not focus.strip() or CONTINUATION.fullmatch(focus.strip()):
                    return failed_excerpt(item, line, size)
                return focused_excerpt(line, size, focus)
            if item["role"] == "tool" and item.get("name") == "search":
                return search_excerpt(line, size, focus)
        return excerpt(line, size)

    def handoff_focus(self, focus, *, continuing=False):
        """Choose log lines locally without copying historical text into instructions."""
        if focus.strip() or not self.adaptive_handoff:
            return focus
        index = self.latest_user_instruction(continuing=continuing)
        return self.history[index]["content"] if index is not None else ""

    def latest_user_instruction(self, *, continuing):
        """Find the last user turn that says more than just 'continue'."""
        # An explicit continuation may cross a committed checkpoint. Consult
        # only original user messages, never model-generated facts or tool text.
        cursor = self.state["cursor"]
        for index in reversed(range(len(self.history))):
            if index < cursor and not (continuing and self.state.get("summary")):
                break
            event = self.history[index]
            if event["role"] != "user":
                continue
            text = event["content"]
            if not CONTINUATION.fullmatch(text.strip()):
                return index
            continuing = True
        return None

    setting_key = staticmethod(setting_key)

    def recovery_sources(self, oldest):
        """Only cross explicit single-setting turns and pure continuations."""
        latest = self.latest_user_instruction(continuing=True)
        if latest is None:
            return
        for index in range(latest, max(0, oldest) - 1, -1):
            event = self.history[index]
            text = event["content"].strip()
            if event["role"] != "user" or CONTINUATION.fullmatch(text):
                continue
            name = self.setting_key(text)
            if name is None:
                if index == latest:
                    yield index, text, None
                return
            yield index, text, name

    def compact(self, focus=""):
        from .compactor import compact

        self.evidence.cache.clear()
        events = self.events(self.handoff_focus(focus))
        if not events:
            return {"status": "empty"}
        return compact(self, events, focus, manual=True)

    def maintain(self, events, pressure):
        from .compactor import compact

        if pressure < 0.5:
            self.cooldown = 0
        if pressure < COMPACT_THRESHOLD:
            return "below_threshold", None
        if len(events) <= 2:
            return "protected_tail", None
        if len(self.history) < self.cooldown:
            return "cooldown", None
        # Keep recent tool replies intact. Bound failed attempts even on huge logs.
        result = compact(self, events[:-2], pressure=pressure)
        self.cooldown = len(self.history) + (4 if result["status"] == "fallback" else 2)
        return "pressure", result

    def baseline(self, current, rules=None):
        # Keep tool instructions and AGENTS.md fixed. Fit other project prose later.
        prefix, _, workspace = self.agent.prefix.partition("Workspace:\n")
        parts = [prefix.rstrip()]
        for path, body in self.agent.workspace.project_docs.items():
            if path.endswith("AGENTS.md"):
                parts.append(path + "\n" + body)
        if rules is None:
            rules = self.rules(current)
        if rules:
            parts.append(
                "Earlier user constraints (latest user corrections override):\n"
                + "\n".join(rules)
            )
        return parts, workspace

    def optional(self, request):
        agent = self.agent
        parts = []
        if agent.feature_enabled("memory"):
            memory = agent.memory_text()
            # ask() also stores this turn in working memory; render it only at the end.
            task = agent.memory.to_dict()["working"]["task_summary"]
            if task == request:
                memory = memory.replace(f"- task: {task}\n", "", 1)
            parts.append(excerpt(memory, 1600))
            if agent.feature_enabled("relevant_memory"):
                notes = agent.memory.retrieval_candidates(request, limit=3)
                # File snippets already go through the freshness-checked working memory.
                # Old episodic copies have no version and must not bypass that check.
                for note in notes:
                    if (
                        note.get("source")
                        and note.get("kind", "episodic") == "episodic"
                    ):
                        continue
                    parts.append(excerpt(note["text"], 400))
        return parts

    def fill_diagnostics(self, events, retained, selected, request, render):
        if not self.adaptive_handoff or not retained or retained == len(events):
            return [], []
        offset = len(selected) - retained
        candidates = historical_diagnostics(
            events, self.history, request, selected[offset:]
        )
        if not candidates:
            return [], []
        terms = focus_terms(request)
        shortened = []
        added = {}
        covered = set()
        for index, text, matches in candidates:
            if matches <= covered:
                continue
            snippet = f"[{index} run_shell] Historical excerpt (verify):\n{text}"
            trial = {**added, index: snippet}
            lines = [trial[i] for i in sorted(trial)]
            prompt = render([*selected[:offset], *lines, *selected[offset:]])
            cost = self.budget.count(prompt)
            if cost > self.budget.limit and not shortened and retained > 2:
                # Keep the latest two replies intact. Commit a single exchange
                # only if the complete prompt fits, including earlier additions.
                start = len(events) - retained
                for relative in range(min(8, retained - 2)):
                    source = events[start + relative][0]
                    pos = offset + relative
                    if not can_shorten(self.history[source], selected[pos], terms):
                        continue
                    trial_lines = selected.copy()
                    shorter = excerpt(selected[pos], 480)
                    trial_lines[pos] = shorter
                    trial_lines[offset:offset] = lines
                    cost = self.budget.count(render(trial_lines))
                    if cost <= self.budget.limit:
                        selected[pos] = shorter
                        shortened.append(source)
                    break
            if cost <= self.budget.limit:
                added = trial
                covered.update(matches)
                if len(added) == 2:
                    break
        selected[offset:offset] = [added[i] for i in sorted(added)]
        return sorted(added), shortened

    def select_recent(self, events, request, render):
        """Pack a contiguous suffix. Apply calibration once to the total bytes."""
        budget = self.budget
        recent = []
        clipped = 0
        base = "" if budget.counter else render([])
        byte_count = len(base.encode("utf8"))
        dense = budget.dense_bytes(base)

        # Insert "[...]" events immediately before "Current user request".
        tokens = budget.count(render([])) if events and budget.split_events else None

        def try_add(line):
            nonlocal byte_count, dense, tokens
            if tokens is not None and line.startswith("["):
                candidate = tokens + budget.count(line + SEPARATOR)
                if candidate > budget.limit:
                    return False
                tokens = candidate
            elif budget.counter:
                tokens = None
                if budget.count(render([line, *reversed(recent)])) > budget.limit:
                    return False
            else:
                total = byte_count + len(line.encode("utf8")) + len(SEPARATOR)
                added = budget.dense_bytes(line)
                if budget.estimate_bytes(total, dense + added) > budget.limit:
                    return False
                byte_count = total
                dense += added
            recent.append(line)
            return True

        for index, line in reversed(events):
            if try_add(line):
                continue
            sizes = (480,)
            if not recent and self.history[index]["role"] == "tool":
                sizes = (480, 240, 120, 60, 48)
            for size in sizes:
                candidate = (
                    self.tool_excerpt(index, line, size, request)
                    if size >= 240
                    else excerpt(line, size)
                )
                if try_add(candidate):
                    break
                if budget.counter and size >= 240:
                    original = excerpt(line, size)
                    if original != candidate and try_add(original):
                        break
            else:
                break
            clipped += 1
        recent.reverse()
        return recent, clipped

    def build(self, request, auto=False, *, suffix=""):
        # A rebuild shares the two-read allowance and cannot request a second summary.
        slots = iter(range(2))
        return self._assemble(request, auto, slots, suffix)

    def _assemble(self, request, auto, slots, suffix, attempt=None):
        self.evidence.cache.clear()
        budget = self.budget
        current = next(
            (
                i
                for i in reversed(range(len(self.history)))
                if self.history[i]["role"] == "user"
            ),
            None,
        )
        if current is not None and self.history[current]["content"] != request:
            current = None
        # Track only keys that could invalidate a checkpoint decision.
        settings = {}
        if self.adaptive_handoff:
            for _, key in self.state.get("setting_links", []):
                settings[key] = -1
            for fact in self.state.get("summary", {}).get("decisions", []):
                key = self.setting_key(fact["text"])
                if key is not None:
                    settings[key] = -1
        continuing = (
            self.adaptive_handoff
            and CONTINUATION.fullmatch(request.strip()) is not None
        )
        lookup = _HistoryIndex(settings, continuing)
        rules, constraint_count = self.rule_views(current, lookup=lookup)
        fixed, workspace = self.baseline(current, rules)
        end = "Current user request:\n" + request + suffix
        # Inherit only the search terms for a standalone continuation. Keep the
        # actual user message, rules and memory query unchanged.
        selection = request
        if continuing:
            index = lookup.instruction
            if index is not None and (
                index >= self.state["cursor"] or self.state.get("summary")
            ):
                selection = self.history[index]["content"] or request
        events = self.events(selection)
        # Keep the current user event eligible as a source for compaction, but render it once.
        optional = ["Workspace:\n" + workspace, *self.optional(request)]

        def render(lines):
            return SEPARATOR.join([*fixed, *lines, end])

        budget.check(render([]))
        visible = [line for i, line in events if i != current]
        # Keep the projection local. A later build may edit history in place.
        projected = self.summary(settings=settings)
        handoff = self.summary_text(projected)
        raw = render([handoff, *optional, *visible])
        before = budget.count(raw)
        saved = 0
        if before >= budget.limit * 0.6 and self.fold_logs:
            folded = []
            for i, line in events:
                if self.history[i].get("name") == "run_shell":
                    header, separator, body = line.partition("\n")
                    candidate = header + separator + fold_log(body)
                    gain = budget.count(line) - budget.count(candidate)
                    if gain > 0:
                        saved += gain
                        line = candidate
                folded.append((i, line))
            events = folded
        if before - saved >= budget.limit * 0.6:
            events = [
                (
                    i,
                    self.tool_excerpt(i, line, 1200, selection)
                    if self.history[i]["role"] == "tool" and pos < len(events) - 2
                    else line,
                )
                for pos, (i, line) in enumerate(events)
            ]
        candidate = render(
            [
                handoff,
                *optional,
                *(line for i, line in events if i != current),
            ]
        )
        pressure = before if candidate == raw else budget.count(candidate)
        del candidate, raw
        refreshed = []
        if self.refresh_reads and auto:
            refs = {i for i, _ in events}
            for facts in self.state.get("summary", {}).values():
                refs.update(i for fact in facts for i in fact["refs"])
            for ref, text in self.evidence.refresh(refs, slots):
                required = [
                    handoff,
                    text,
                    *(excerpt(s, 480) for i, s in events[-2:] if i != current),
                ]
                if budget.count(render(required)) <= budget.limit:
                    fixed.append(text)
                    refreshed.append(ref)
        self.minimum = render(
            [excerpt(line, 480) for i, line in events[-2:] if i != current]
        )
        decision = "rebuild" if attempt else "preview"
        if auto and attempt is None:
            decision, attempt = self.maintain(events, pressure / budget.limit)
            if attempt and attempt.get("evidence_changed"):
                return self._assemble(request, auto, slots, suffix, attempt)
            if attempt is not None:
                # The checkpoint or its evidence may have changed during inference.
                projected = self.summary()
                handoff = self.summary_text(projected)
        events = [
            (i, line)
            for i, line in events
            if i >= self.state["cursor"] and i != current
        ]
        # Leave room for a minimal diagnostic when the latest event is a tool.
        reserve = []
        if events and self.history[events[-1][0]]["role"] == "tool":
            reserve.append(excerpt(events[-1][1], 48))
            if budget.count(render(reserve)) > budget.limit:
                reserve.clear()
        summary, omitted = self.fit_summary(
            projected,
            handoff,
            lambda text: budget.count(render([text, *reserve])) <= budget.limit,
        )
        if summary:
            fixed.append(summary)
            budget.check(render([]))
        selected, clipped = self.select_recent(events, selection, render)
        retained = len(selected)
        for part in optional:
            if budget.count(render([part, *selected])) > budget.limit:
                shorter = excerpt(part, 400)
                if (
                    shorter == part
                    or budget.count(render([shorter, *selected])) > budget.limit
                ):
                    continue
                part = shorter
            selected.insert(0, part)
        recovered, shortened = self.fill_diagnostics(
            events, retained, selected, selection, render
        )
        restored = search_recovery.restore(self, selection, summary, selected, render)
        prompt = render(selected)
        checked_cost = budget.check(prompt)
        self.last = {
            "input_estimate": checked_cost,
            "input_limit": budget.limit,
            "folded_tokens": saved,
            "refreshed_events": refreshed,
            "compaction": attempt,
            "decision": decision,
            "threshold": COMPACT_THRESHOLD,
            "cooldown_events": max(0, self.cooldown - len(self.history)),
            "event_selection": {
                "candidates": len(events),
                "recent_count": retained,
                "recent_start": events[-retained][0] if retained else None,
                "history_end": len(self.history),
                "request_event": current
                if current is not None and current >= self.state["cursor"]
                else None,
            },
            "pressure": pressure / budget.limit,
            "candidate_tokens": before,
            "prompt_chars": len(prompt),
            "prompt_over_budget": False,
            "budget_reductions": [],
            "dropped_events": len(events) - retained - len(recovered),
            "restored_search_lines": restored,
            "diagnostic_events": recovered,
            "shortened_events": shortened,
            "clipped_to_fit": clipped + len(shortened),
            "omitted_summary_facts": omitted,
            "count_method": "tokenizer" if budget.counter else "estimated",
            "cursor": self.state["cursor"],
            "constraint_count": constraint_count,
        }
        if auto:
            self.last_action = self.last
        return prompt, dict(self.last)

    def observe_trace(self, row):
        if row["event"] == "run_started":
            self._stats = ContextStats()
        elif self._stats is not None:
            self._stats.observe(row)

    def run_stats(self):
        return asdict(self._stats) if self._stats is not None else None

    def status(self):
        """Read only recorded metadata. Never render a synthetic empty request."""
        meta = self.last_action or self.last
        state = self.agent.session.get("context_v2", {})
        return {
            "source": "last_action"
            if self.last_action
            else "preview"
            if meta
            else "unbuilt",
            "window": self.budget.window,
            "input_limit": self.budget.limit,
            "output_reserve": self.budget.output,
            "safety": self.budget.reserve,
            "cursor": state.get("cursor", 0),
            "compactions": state.get("count", 0),
            "prompt_cursor": meta.get("cursor"),
            "last_compaction": self.attempt or None,
            "run": self.run_stats(),
            **{
                key: meta.get(key)
                for key in (
                    "input_estimate",
                    "count_method",
                    "constraint_count",
                    "candidate_tokens",
                    "decision",
                    "threshold",
                    "cooldown_events",
                    "event_selection",
                    "pressure",
                    "folded_tokens",
                    "dropped_events",
                    "clipped_to_fit",
                    "omitted_summary_facts",
                    "refreshed_events",
                    "diagnostic_events",
                    "shortened_events",
                )
            },
        }

    def command(self, command, arg=""):
        if command == "/context":
            return json.dumps(self.status(), indent=2)
        self.evidence.cache.clear()
        if command == "/compact":
            return json.dumps(self.compact(arg))
        if command == "/checkpoint":
            return self.summary_text() or "No handoff yet."
        if command in ("/pin", "/unpin", "/rules"):
            ignored = self.state.setdefault("ignored", [])
            if arg and command == "/pin":
                if arg in ignored:
                    ignored.remove(arg)
                self.pin(arg)
            if arg and command == "/unpin":
                if arg in self.state["pins"]:
                    self.state["pins"].remove(arg)
                if arg in self.rules():
                    ignored.append(arg)
            self.agent.session_store.save(self.agent.session)
            return "\n".join(self.rules()) or "No active rules."
        if command == "/evidence" and arg:
            return self.evidence.recover({"event": int(arg)})
        results = []
        for i, item in enumerate(self.history):
            if command == "/evidence" and "evidence" not in item:
                continue
            if arg.casefold() not in item["content"].casefold():
                continue
            state = "stale" if self.evidence.stale(i) else "recorded"
            results.append(
                f"#{i} {state} {item.get('name', item['role'])} {excerpt(item['content'], 120)}"
            )
        return self.agent.redact_text("\n".join(results[-30:]) or "No matching events.")
