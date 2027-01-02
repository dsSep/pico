"""Fingerprint Python search evidence without opening paths from tool text."""

import hashlib
import json
import os
import re
import stat
from pathlib import Path

from .workspace import IGNORED_PATH_NAMES

_ROW = re.compile(r"(.+\.py):([1-9][0-9]{0,8}):(.*)")


def sources(root):
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.name in IGNORED_PATH_NAMES or entry.is_symlink():
                    continue
                if (
                    os.name == "nt"
                    and entry.stat(follow_symlinks=False).st_file_attributes
                    & stat.FILE_ATTRIBUTE_REPARSE_POINT
                ):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.name.endswith(".py") and entry.is_file(
                    follow_symlinks=False
                ):
                    yield Path(entry.path)


def literal(text, pattern):
    """Narrow only when a plain identifier covers every transmitted source row."""
    if not isinstance(pattern, str) or not re.fullmatch(
        r"[a-zA-Z_][a-zA-Z_0-9]{1,79}", pattern
    ):
        return None
    needle = pattern.lower()
    if not re.search(r"\bdef\s+" + needle + r"\s*\(", text.lower()):
        return None
    for line in text.splitlines():
        row = _ROW.fullmatch(line)
        if not row or needle not in row[3].lower():
            return None
    return needle


def scope(text, pattern):
    """Version the matching rule so saved literal fingerprints stay comparable."""
    symbol = literal(text, pattern)
    if not symbol:
        return None
    word = re.compile(r"\b" + re.escape(symbol) + r"\b", re.IGNORECASE)
    if all(word.search(_ROW.fullmatch(line)[3]) for line in text.splitlines()):
        return "word:" + symbol
    return symbol


def fingerprint(agent, rows=None, *, symbol=None):
    return fingerprints(agent, [symbol], rows)[symbol]


def fingerprints(agent, symbols, rows=None):
    """One source traversal per batch. Do not cache file bytes across requests."""
    missing = dict.fromkeys(symbols)
    root = getattr(agent, "root", None)
    if not isinstance(root, Path):
        return missing
    needles = {
        symbol: symbol.removeprefix("word:").encode() if symbol else None
        for symbol in missing
    }
    words = {
        key: re.compile(rb"\b" + re.escape(needle) + rb"\b")
        for key, needle in needles.items()
        if key and key.startswith("word:")
    }
    snapshots = {symbol: {} for symbol in missing}
    try:
        for path in sources(root):
            data = path.read_bytes()
            # Still inspect new files and files that did not match at capture.
            lower = data.lower() if any(needles.values()) else b""
            hits = [
                symbol
                for symbol, needle in needles.items()
                if not needle
                or (
                    needle in lower
                    and (symbol not in words or words[symbol].search(lower))
                )
            ]
            if not hits:
                continue
            relative = path.relative_to(root).as_posix()
            digest = hashlib.sha256(data).hexdigest()
            for symbol in hits:
                snapshots[symbol][relative] = digest
            if rows:
                # Match against enumerated files, never resolve a returned location.
                matches = rows.pop(relative, []) + rows.pop(path.as_posix(), [])
                if matches:
                    lines = data.decode("utf8").splitlines()
                    if any(
                        n > len(lines) or lines[n - 1].rstrip() != value
                        for n, value in matches
                    ):
                        return missing
    except (OSError, UnicodeError):
        return missing
    if rows:
        return missing
    return {
        symbol: hashlib.sha256(
            json.dumps(snapshot, sort_keys=True).encode()
        ).hexdigest()
        for symbol, snapshot in snapshots.items()
    }


def capture(agent, text, symbol=None):
    if not isinstance(getattr(agent, "root", None), Path):
        return None
    rows = {}
    for line in text.splitlines():
        match = _ROW.fullmatch(line)
        if not match:
            return None
        path = match[1].replace("\\", "/").removeprefix("./")
        rows.setdefault(path, []).append((int(match[2]), match[3].rstrip()))
    # None means unsupported input. An empty digest means verification failed.
    return fingerprint(agent, rows, symbol=symbol) or ""
