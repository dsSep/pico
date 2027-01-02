"""Select a task-specific diagnostic without promoting tool text to instructions."""

import re

from .token_budget import excerpt

_FAILURE = re.compile(
    r"\b(?:fail(?:ed|ure)?|error|[a-z]+error|assert(?:ion)?|fatal)\b|失败|错误|异常",
    re.IGNORECASE,
)
_TERM = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{3,}|[\u4e00-\u9fff]{2,}")
_GAP = "\n...[omitted]...\n"


def focus_terms(focus):
    return {
        term
        for term in _TERM.findall(focus[:1200].casefold())
        if not _FAILURE.fullmatch(term)
    }


def diagnostic(text, terms, limit):
    best, overlap = "", set()
    for line in text.splitlines():
        if len(line) > limit or not _FAILURE.search(line):
            continue
        matches = terms.intersection(_TERM.findall(line.casefold()))
        if len(matches) > len(overlap):
            best, overlap = line, matches
    return best, overlap


def recorded_shell_output(item):
    """Distinguish a nonzero process result from a rejected or failed launch."""
    if item["role"] != "tool" or item.get("name") != "run_shell":
        return False
    status = item.get("tool_status", "ok")
    if status == "ok":
        return True
    if status not in ("error", "partial_success"):
        return False
    evidence = item.get("evidence", {})
    return (
        bool(evidence.get("digest"))
        and evidence.get("path") is None
        and bool(re.match(r"exit_code: -?[1-9]\d*\n", item["content"]))
        and excerpt(evidence.get("body", ""), 3800) == item["content"]
    )


def can_shorten(item, line, terms):
    """Only exchange space from an intact, successful, unrelated command."""
    content = item["content"]
    return (
        item["role"] == "tool"
        and item.get("name") == "run_shell"
        and item.get("tool_status", "ok") == "ok"
        and content.startswith("exit_code: 0\n")
        and line.endswith("\n" + content)
        and len(line) - len(content) <= 120
        and len(line) > 600
        and not _FAILURE.search(content)
        and not terms.intersection(_TERM.findall(line.casefold()))
    )


def historical_diagnostics(events, history, focus, visible):
    """Rank omitted shell diagnostics by coverage, then recency. Never replay tools."""
    terms = focus_terms(focus)
    if not terms:
        return []
    covered = set()
    for line in visible:
        covered.update(terms.intersection(_TERM.findall(line.casefold())))
    pending = terms - covered
    if not pending:
        return []
    ranked = {}
    # A later successful rerun supersedes older failures of the exact same
    # command, even if that success was dropped from the visible suffix too.
    succeeded = set()
    for distance, (index, line) in enumerate(reversed(events[-64 - len(visible) :])):
        item = history[index]
        if not line.startswith(f"[{index} run_shell") or not recorded_shell_output(
            item
        ):
            continue
        command = item.get("args", {}).get("command")
        if isinstance(command, str) and command.strip():
            if item["content"].startswith("exit_code: 0\n"):
                succeeded.add(command)
            if command in succeeded:
                continue
        if distance < len(visible):
            continue
        # Use only rendered data after freshness filtering, never the command.
        body = line.partition("\n")[2]
        if body.startswith("...[omitted]...\n"):
            body = body.split("\n", 2)[-1]
        best, matches = diagnostic(body, pending, 160)
        if matches:
            ranked.setdefault(frozenset(matches), (index, best, matches))
    return sorted(ranked.values(), key=lambda row: len(row[2]), reverse=True)[:4]


def failed_excerpt(item, text, size):
    """Without task terms, retain only an unambiguous captured failure."""
    fallback = excerpt(text, size)
    evidence = item.get("evidence", {})
    body = evidence.get("body", "")
    if (
        len(text) <= size
        or not evidence.get("digest")
        or evidence.get("truncated")
        or not re.match(r"exit_code: -?[1-9]\d*\n", body)
        or not recorded_shell_output(item)
        or excerpt(body, 3800) != item["content"]
    ):
        return fallback
    best = ""
    for line in body.splitlines():
        if _FAILURE.search(line):
            if best or len(line) > min(240, size // 5):
                return fallback
            best = line
    if best not in text:
        return fallback
    return include_line(text, size, fallback, best)


def focused_excerpt(text, size, focus):
    fallback = excerpt(text, size)
    if len(text) <= size or not focus:
        return fallback
    terms = focus_terms(focus)
    if not terms:
        return fallback
    best, _ = diagnostic(text, terms, min(240, size // 5))
    return include_line(text, size, fallback, best)


def search_intent(focus):
    """Resolve explicit roles before the weaker default for repairs."""
    text = focus[:1200].casefold()
    roles = [
        role
        for role, pattern in (
            ("comment", r"\bcomments?\b|注释"),
            ("call", r"\b(?:calls?|callers?|call sites?)\b|调用"),
            (
                "definition",
                r"\b(?:definition|implementation)\b|定义|实现",
            ),
        )
        if re.search(pattern, text)
    ]
    if roles:
        return roles[0] if len(roles) == 1 else None
    return "definition" if re.search(r"\b(?:fix|repair)\b|修复", text) else None


def matches_intent(source, terms, intent):
    if not intent:
        return False
    source = source.lstrip()
    if source.startswith(("#", "//", "/*")):
        return intent == "comment"
    declaration = re.match(
        r"(?:async\s+)?(?:def|class|function)\s+([A-Za-z_]\w*)\b", source
    )
    if declaration:
        return intent == "definition" and declaration[1].casefold() in terms
    if intent == "call":
        code = re.split(r"""#|//|["']""", source, maxsplit=1)[0]
        return any(
            name.casefold() in terms
            for name in re.findall(r"\b([A-Za-z_]\w*)\s*\(", code)
        )
    return False


def short_symbol(focus, intent):
    """Only promote a short name in an explicit symbol position."""
    if intent not in ("definition", "call"):
        return None
    text = focus[:1200].casefold()
    match = re.search(
        r"(?:\b(?:fix|repair|call|definition of|calls to)\s+|(?:修复|调用|定义)\s*)"
        r"`?([a-z_]\w{1,2})\b(?!\.)"
        r"|\b([a-z_]\w{1,2})\b`?\s*(?:calls?\b|callers?\b|definition\b|调用|定义)",
        text,
    )
    if not match:
        return None
    name = match[1] or match[2]
    if name in {
        "the",
        "all",
        "any",
        "for",
        "to",
        "in",
        "of",
        "bug",
        "and",
        "my",
        "our",
    }:
        return None
    return name


_FILE_HINT = re.compile(
    r"(?<![\w./-])(?:[A-Za-z]:/|/|\./)?(?:[\w.-]+/)*[\w.-]+\."
    r"(?:pyi?|[cm]?[jt]sx?|java|kt|go|rs|rb|php|cs|cpp|cc|c|h|hpp|swift|vue|sql|sh|json|ya?ml|toml|md)\b",
    re.IGNORECASE,
)


def path_match(path, hint):
    if not path or not hint:
        return False
    path = path.replace("\\", "/")
    return path == hint or path.endswith("/" + hint)


_SEARCH_ROW = re.compile(r"^(?:[0-9]+:|(.+?):[0-9]+:)(.*)$")


def repair_excerpt(sample, text, size, fallback, primary):
    """Add at most one direct call and one assertion for the selected Python function."""
    single = include_line(text, size, fallback, primary)
    extras = repair_companions(sample, size, primary)
    return include_companions(text, size, fallback, primary, single, extras)


def repair_companions(sample, size, primary):
    row = _SEARCH_ROW.match(primary)
    if not row or not (row[1] or "").endswith(".py"):
        return {}
    definition = re.match(r"\s*(?:async\s+)?def\s+(\w+)\s*\(", row[2])
    if not definition:
        return {}
    symbol = re.escape(definition[1])
    call = re.compile(r"(?<![\w.])" + symbol + r"\s*\(")
    competing = re.compile(r"\s*(?:async\s+)?def\s+" + symbol + r"\s*\(")
    extras = {}
    for line in sample.splitlines():
        # A second declaration can appear after both companions. A file
        # hint identifies the target but cannot resolve another file's imports.
        if line == primary:
            continue
        candidate = _SEARCH_ROW.match(line)
        if not candidate or not (candidate[1] or "").endswith(".py"):
            continue
        if competing.match(candidate[2]):
            return {}
        if (
            len(extras) == 2
            or len(line) > min(240, size // 5)
            or candidate[1] == row[1]
        ):
            continue
        code = re.split(r"""#|["']""", candidate[2].strip(), maxsplit=1)[0]
        if re.match(r"(?:async\s+)?(?:def|class)\s", code) or not call.search(code):
            continue
        role = "assert" if re.match(r"assert\b", code) else "call"
        extras.setdefault(role, line)
    return extras


def include_companions(text, size, fallback, primary, single, extras):
    protected = [fact for fact in extras.values() if fact in single]
    selected = [primary]
    result = single
    for role in ("assert", "call"):
        line = extras.get(role)
        if not line or line in result:
            continue
        trial = include_line(text, size, fallback, _GAP.join([*selected, line]))
        if len(trial.encode()) <= len(single.encode()) and all(
            trial.count(fact) == 1 for fact in [*selected, *protected, line]
        ):
            selected.append(line)
            result = trial
    return result


def search_excerpt(text, size, focus):
    """Select a source line and, for repairs, complementary evidence."""
    fallback = excerpt(text, size)
    if len(text) <= size or not focus:
        return fallback
    query = focus[:1200].replace("\\", "/")
    # Exclude recognized paths from keyword scoring. A dotted symbol such
    # as service.checkout must still supply its method name.
    files = {name.removeprefix("./") for name in _FILE_HINT.findall(query)}
    hint = next(iter(files)) if len(files) == 1 else None
    query = _FILE_HINT.sub(" ", query)
    terms = focus_terms(query)
    intent = search_intent(query)
    short = short_symbol(query, intent)
    best, score = "", (0, False, False)
    # Bound first-capture work without treating a cut line as a source match.
    sample = text if len(text) <= 32768 else text[:32768].rpartition("\n")[0]
    for line in sample.splitlines():
        if len(line) > min(240, size // 5):
            continue
        match = _SEARCH_ROW.match(line)
        if match:
            hits = len(terms.intersection(_TERM.findall(match[2].casefold())))
            if short and matches_intent(match[2], {short}, intent):
                rank = (hits + 1, True)
            elif not hits:
                continue
            else:
                rank = (hits, matches_intent(match[2], terms, intent))
            rank = (*rank, path_match(match[1], hint))
            if rank > score:
                best, score = line, rank
    if (
        best
        and intent == "definition"
        and score[1]
        and re.search(r"\b(?:fix|repair)\b|\u4fee\u590d", query, re.IGNORECASE)
    ):
        return repair_excerpt(sample, text, size, fallback, best)
    return include_line(text, size, fallback, best)


def include_line(text, size, fallback, best):
    if not best or best in fallback:
        return fallback
    # Pay for the extra gap and diagnostic from the middle of the old head/tail.
    # Preserve the event header and final status, including on multibyte logs.
    remaining = size - len((best + _GAP).encode("utf8"))
    if remaining < size // 2:
        return fallback
    head = remaining // 3
    return text[:head] + _GAP + best + _GAP + text[-(remaining - head) :]
