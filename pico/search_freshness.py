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


def fingerprint(agent, rows=None):
    root = getattr(agent, "root", None)
    if not isinstance(root, Path):
        return None
    snapshot = {}
    try:
        for path in sources(root):
            data = path.read_bytes()
            relative = path.relative_to(root).as_posix()
            snapshot[relative] = hashlib.sha256(data).hexdigest()
            if rows:
                # Match against enumerated files, never resolve a returned location.
                matches = rows.pop(relative, []) + rows.pop(path.as_posix(), [])
                if matches:
                    lines = data.decode("utf8").splitlines()
                    if any(
                        n > len(lines) or lines[n - 1].rstrip() != value
                        for n, value in matches
                    ):
                        return None
    except (OSError, UnicodeError):
        return None
    if rows:
        return None
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


def capture(agent, text):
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
    return fingerprint(agent, rows) or ""
