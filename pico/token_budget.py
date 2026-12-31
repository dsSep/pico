"""Count the complete rendered input, including separators, before each request."""

import re
from math import ceil

# Runs containing digits include timestamps, hex IDs and encoded tool payloads.
# Anchor the start so a long alphabetic string is scanned only once.
_DENSE = re.compile(
    r"(?<![a-zA-Z0-9+/_:])(?=[a-zA-Z0-9+/_:]{4})[a-zA-Z+/_:]*[0-9][a-zA-Z0-9+/_:]*"
)
_DENSE_FLOOR = 0.75


def encoding_counter(name):
    """Load only on explicit opt-in. Treat special-looking user text as ordinary data."""
    try:
        import tiktoken
    except ImportError as exc:
        raise ValueError(
            "--context-encoding requires tiktoken. Install with pip install tiktoken."
        ) from exc

    try:
        encoding = tiktoken.get_encoding(name)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(
            f"Cannot load {name}. Check the tiktoken version and vocabulary cache."
        ) from exc

    return _EncodingCounter(encoding, name)


class _EncodingCounter:
    def __init__(self, encoding, name):
        self.encoding = encoding
        self.name = name

    def __call__(self, text):
        return len(self.encoding.encode_ordinary(text))


class TokenBudget:
    def __init__(self, window, output, counter=None):
        self.window = int(window)
        self.reserve = max(256, self.window // 16)
        self.output = max(output, 768)
        self.limit = self.window - self.output - self.reserve
        if self.limit < 1024:
            raise ValueError("context window too small for output and safety reserve")
        self.counter = counter
        self.scale = 1.0

    def count(self, text):
        if self.counter:
            return self.counter(text)
        # Conservative cold start for byte-level BPE. Calibrate on provider usage.
        return self.estimate_bytes(len(text.encode("utf8")), self.dense_bytes(text))

    @property
    def split_events(self):
        # For these two pre-tokenizers, a newline followed by "[" or an ASCII
        # letter ends a piece. Keep the newline on the left (punctuation may
        # absorb it). Arbitrary counters need a complete render on every trial.
        return isinstance(self.counter, _EncodingCounter) and self.counter.name in {
            "o200k_base",
            "cl100k_base",
        }

    def dense_bytes(self, text):
        if self.scale >= _DENSE_FLOOR:
            return 0
        return sum(m.end() - m.start() for m in _DENSE.finditer(text))

    def estimate_bytes(self, length, dense=0):
        # Round only once after adding all chunks, including separators.
        return ceil(
            (length - dense) * self.scale + dense * max(self.scale, _DENSE_FLOOR)
        )

    def observe(self, text, actual):
        # Usage is optional telemetry. A malformed value must not lose a completed answer.
        if self.counter or not text:
            return
        if (
            not isinstance(actual, int)
            or isinstance(actual, bool)
            or not 0 < actual <= self.window
        ):
            return
        ratio = 1.25 * actual / len(text.encode("utf8"))
        self.scale = min(1.0, max(0.35, ratio, self.scale * 0.85))

    def check(self, text):
        cost = self.count(text)
        if cost > self.limit:
            raise RuntimeError(
                "context limit exceeded: shorten the request or unpin old rules"
            )
        return cost


def excerpt(text, size):
    if len(text) <= size:
        return text
    # Keep the end of test logs, where the failing assertion usually appears.
    return text[: size // 3] + "\n...[omitted]...\n" + text[-(size - size // 3) :]
