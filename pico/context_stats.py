"""Run totals from trace events. Do not retain prompts, paths or tool output."""

from dataclasses import dataclass


@dataclass
class ContextStats:
    prompts: int = 0
    peak_input: int = 0
    attempts: int = 0
    committed: int = 0
    fallbacks: int = 0
    errors: int = 0
    evidence_changes: int = 0
    committed_events: int = 0
    estimated_reduction: int = 0
    duration_ms: int = 0

    def observe(self, row):
        if row["event"] == "prompt_built":
            self.prompts += 1
            self.peak_input = max(
                self.peak_input, row["prompt_metadata"]["input_estimate"]
            )
        elif row["event"] == "compaction_finished":
            self.attempts += 1
            self.duration_ms += row["duration_ms"]
            self.evidence_changes += int(row.get("evidence_changed", False))
            if row["status"] == "ok":
                self.committed += 1
                self.committed_events += row["committed_events"]
                self.estimated_reduction += (
                    row["replaced_tokens"] - row["summary_tokens"]
                )
            elif row["status"] == "fallback":
                self.fallbacks += 1
            else:
                self.errors += 1
