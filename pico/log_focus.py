"""Select a task-specific diagnostic without promoting tool text to instructions."""

import re

from .token_budget import excerpt

_FAILURE = re.compile(
    r"\b(?:fail(?:ed|ure)?|error|[a-z]+error|assert(?:ion)?|fatal)\b|失败|错误|异常",
    re.IGNORECASE,
)
_TERM = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{3,}|[\u4e00-\u9fff]{2,}")
_GAP = "\n...[omitted]...\n"


def focused_excerpt(text, size, focus):
    fallback = excerpt(text, size)
    if len(text) <= size or not focus:
        return fallback
    terms = {
        term
        for term in _TERM.findall(focus[:1200].casefold())
        if not _FAILURE.fullmatch(term)
    }
    if not terms:
        return fallback
    best, score = "", 0
    for line in text.splitlines():
        if len(line) > min(240, size // 5) or not _FAILURE.search(line):
            continue
        matches = terms.intersection(_TERM.findall(line.casefold()))
        if len(matches) > score:
            best, score = line, len(matches)
    if not best or best in fallback:
        return fallback
    # Pay for the extra gap and diagnostic from the middle of the old head/tail.
    # Preserve the event header and final status, including on multibyte logs.
    remaining = size - len((best + _GAP).encode("utf8"))
    if remaining < size // 2:
        return fallback
    head = remaining // 3
    return text[:head] + _GAP + best + _GAP + text[-(remaining - head) :]
