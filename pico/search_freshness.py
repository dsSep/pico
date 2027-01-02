"""Fingerprint Python search evidence without opening paths from tool text."""

import ast
import hashlib
import io
import json
import os
import re
import stat
import tokenize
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
    sources = [_ROW.fullmatch(line)[3] for line in text.splitlines()]
    if all(word.search(source) for source in sources):
        # If any captured row might be a comment, keep checking its exact bytes.
        return (
            "word:" if any("#" in source for source in sources) else "function:"
        ) + symbol
    return symbol


def source_view(data):
    """Return searchable code and bytes through the last code line, preserving locations."""
    raw = data.rstrip(b"\r\n")
    if b"#" not in data or len(data) > 262144:
        return data.lower(), raw
    try:
        text = data.decode("utf8")
        lines = text.split("\n")
        # Without string delimiters a hash always starts a Python comment.
        # Keep the tokenizer for quoted literals and explicit continuations.
        if '"' not in text and "'" not in text and "\\" not in text:
            code = [line.partition("#")[0] for line in lines]
        else:
            code = lines.copy()
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type == tokenize.ERRORTOKEN:
                    return data.lower(), raw
                if token.type == tokenize.COMMENT:
                    row, col = token.start
                    code[row - 1] = code[row - 1][:col]
        end = len(code)
        while end and not code[end - 1].strip():
            end -= 1
        return "\n".join(code).encode().lower(), "\n".join(lines[:end]).encode().rstrip(
            b"\r\n"
        )
    except (UnicodeError, SyntaxError, tokenize.TokenError):
        return data.lower(), raw


def function_source(data, word):
    """Drop only simple trailing helpers whose names never occur in retained code."""
    if len(data) > 65536 or b"def " not in data:
        return data
    try:
        text = data.decode("utf8")
        tree = ast.parse(text)
    except (SyntaxError, UnicodeError, ValueError, RecursionError):
        return data
    if re.search(
        r"\b(?:globals|locals|eval|exec|getattr|vars|__dict__|__getattr__)\b", text
    ):
        return data
    lines = data.split(b"\n")
    end = len(lines)
    for node in reversed(tree.body[-16:]):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        args = node.args
        if (
            node.decorator_list
            or node.returns
            or getattr(node, "type_params", None)
            or args.defaults
            or any(args.kw_defaults)
            or any(
                a and a.annotation
                for a in [
                    *args.posonlyargs,
                    *args.args,
                    *args.kwonlyargs,
                    args.vararg,
                    args.kwarg,
                ]
            )
            or node.name.startswith("__")
        ):
            break
        start = node.lineno - 1
        if word.search(b"\n".join(lines[start:end]).lower()):
            break
        prefix = b"\n".join(lines[:start])
        if node.name.encode() in prefix:
            break
        end = start
    if end == len(lines):
        return data
    return source_view(b"\n".join(lines[:end]))[1]


def fingerprint(agent, rows=None, *, symbol=None):
    return fingerprints(agent, [symbol], rows)[symbol]


def fingerprints(agent, symbols, rows=None):
    """One source traversal per batch. Do not cache file bytes across requests."""
    missing = dict.fromkeys(symbols)
    root = getattr(agent, "root", None)
    if not isinstance(root, Path):
        return missing
    needles = {
        symbol: symbol.removeprefix("word:")
        .removeprefix("code:")
        .removeprefix("function:")
        .encode()
        if symbol
        else None
        for symbol in missing
    }
    words = {
        key: re.compile(rb"\b" + re.escape(needle) + rb"\b")
        for key, needle in needles.items()
        if key and key.startswith(("word:", "code:", "function:"))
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
            view = None
            for symbol in hits:
                if symbol and symbol.startswith(("code:", "function:")):
                    if view is None:
                        view, significant = source_view(data)
                        code_digest = hashlib.sha256(significant).hexdigest()
                    if words[symbol].search(view):
                        if symbol.startswith("function:"):
                            filtered = function_source(significant, words[symbol])
                            snapshots[symbol][relative] = hashlib.sha256(
                                filtered
                            ).hexdigest()
                        else:
                            snapshots[symbol][relative] = code_digest
                else:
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
