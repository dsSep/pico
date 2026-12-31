"""Count the complete rendered input, including separators, before each request."""

from math import ceil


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
        return self.estimate_bytes(len(text.encode("utf8")))

    def estimate_bytes(self, length):
        return ceil(length * self.scale)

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
        if self.count(text) > self.limit:
            raise RuntimeError(
                "context limit exceeded: shorten the request or unpin old rules"
            )


def excerpt(text, size):
    if len(text) <= size:
        return text
    # Keep the end of test logs, where the failing assertion usually appears.
    return text[: size // 3] + "\n...[omitted]...\n" + text[-(size - size // 3) :]
