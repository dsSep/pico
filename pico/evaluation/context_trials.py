"""Six-arm seeded continuation experiment. Only synthetic inputs leave the machine."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

from pico import Pico, SessionStore, WorkspaceContext
from pico.compactor import INSTRUCTIONS
from pico.context_evidence import signature

CATEGORIES = ("constraint", "log", "stages", "rejected", "drift", "twice")
KEYS = ("timeout_ms", "batch_size", "retry_delay", "cache_ttl", "queue_limit")
MODEL = "deepseek-flash"
LIMIT = 11232  # 12800 minus 800 safety and 768 output
LOCK = threading.Lock()
spent = 0.0
CAP = 12.0


class TrialStopped(Exception):
    """Fatal run-wide error. Do not convert it into a model fallback."""


STOP = threading.Event()


class Client:
    def __init__(self):
        self.calls = []
        self.last_completion_metadata = {}

    def complete(self, prompt, max_new_tokens, **kwargs):
        global spent
        if STOP.is_set():
            raise TrialStopped("trial stopped")
        prompt = prompt.replace(str(self.root), "/fixture")
        assert len(prompt.encode()) <= LIMIT
        payload = dict(
            model=MODEL,
            messages=[dict(role="user", content=prompt)],
            temperature=0.4,
            max_tokens=max_new_tokens,
            thinking={"type": "disabled"},
        )
        request = urllib.request.Request(
            "https://api.deepseek.com/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + os.environ["PICO_DEEPSEEK_API_KEY"],
            },
        )
        with LOCK:
            if spent >= CAP:
                STOP.set()
                raise TrialStopped("experiment cap")
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=70) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 402, 403, 404):
                STOP.set()
                raise TrialStopped(f"provider HTTP {exc.code}") from None
            raise
        usage = data["usage"]
        hit = usage.get("prompt_cache_hit_tokens", 0)
        inp, out = usage["prompt_tokens"], usage["completion_tokens"]
        cost = (inp - hit + 0.02 * hit + 4 * out) / 1e6
        with LOCK:
            spent += 2 * cost
        self.last_completion_metadata = dict(
            input_tokens=inp, output_tokens=out, cached_tokens=hit
        )
        self.calls.append(
            dict(
                **self.last_completion_metadata,
                compact=prompt.startswith(INSTRUCTIONS),
                seconds=round(time.monotonic() - start, 3),
                offpeak=cost,
                model=data["model"],
                id=hashlib.sha256(data["id"].encode()).hexdigest()[:20],
                timestamp=int(time.time()),
            )
        )
        return data["choices"][0]["message"]["content"]


class Trial(Pico):
    def refresh_prefix(self, force=False):
        # Never load the surrounding checkout or its Git status.
        self._apply_prefix_state(self.build_prefix())
        return dict(workspace_changed=False, prefix_changed=False)

    def validate_tool(self, name, args):
        if name != "read_file" or args.get("path") != "policy.json":
            raise ValueError("read policy.json only")
        super().validate_tool(name, args)

    def _build_prompt_and_metadata(self, user_message, *, maintain=False):
        if self.arm == "A":
            events = self.session["history"]
            prompt = self.prefix + "\nCurrent user request:\n" + user_message
            for n in range(1, len(events) + 1):
                trial = (
                    self.prefix
                    + "\n"
                    + self.context_manager._raw_history_text(events[-n:])
                    + "\nCurrent user request:\n"
                    + user_message
                )
                if len(trial.encode()) > LIMIT:
                    break
                prompt = trial
            return prompt, {"prompt_chars": len(prompt)}
        prompt, meta = super()._build_prompt_and_metadata(
            user_message, maintain=maintain
        )
        self.refreshes += len(meta.get("refreshed_events", []))
        self.folded += meta.get("folded_tokens", 0)
        return prompt, meta

    def emit_trace(self, task_state, event, payload=None):
        if event == "compaction_finished":
            self.audit.append(
                {
                    key: payload.get(key)
                    for key in ("summary_limit", "summary_size", "repairs", "cursor")
                }
            )
            self.compressions.append(payload["status"])
            if payload.get("reason"):
                self.fallbacks.append(payload["reason"])
        return super().emit_trace(task_state, event, payload)


def retention(summary, sources):
    """Measure literal presence and source attribution separately, not entailment."""
    if not sources:
        return None, None
    numbers = {
        int(n)
        for items in summary.values()
        for fact in items
        for n in re.findall(r"\b[0-9]+\b", fact["text"])
    }
    supported = set()
    for section, facts in summary.items():
        if section == "excluded":
            continue
        for fact in facts:
            if fact["text"].startswith("Stale evidence "):
                continue
            for value, source in sources.items():
                if source in fact["refs"] and re.search(
                    rf"(?<![\w#\u2212+.-])(?<!\d,){value}(?!\w|[.,]\d)", fact["text"]
                ):
                    supported.add(value)
    return sources.keys() <= numbers, sources.keys() <= supported


def run(root, task, repeat, arm, profile="legacy"):
    cat, field = CATEGORIES[task // 5], KEYS[task % 5]
    rng = random.Random(task + 467)
    target, old, factor = rng.sample(range(101, 988), 3)
    client = Client()
    client.root = root
    ws = WorkspaceContext(str(root), str(root), "fixture", "main", "clean", [], {})
    agent = Trial(
        client,
        ws,
        SessionStore(root / ".pico/sessions"),
        max_steps=2,
        max_new_tokens=160,
        allowed_tools=["read_file"],
        approval_policy="never",
        max_depth=0,
    )
    agent.arm, agent.compressions = arm, []
    agent.audit = []
    agent.fallbacks, agent.refreshes, agent.folded = [], 0, 0
    engine = agent.configure_context(
        12800,
        counter=lambda s: len(s.encode()),
        refresh_reads=arm in "GIJ",
        adaptive_handoff=arm == "J",
        fold_logs=arm in "HIJ",
    )
    agent.context_manager.total_budget = LIMIT
    if arm in "AB":
        agent.context_engine = None
    if arm in "ABC":
        engine.maintain = lambda *args: None
    if arm in "ABCD":
        engine.rules = lambda *args: []
    if arm not in "FGHIJ":
        engine.evidence.stale = lambda i: False
    history = agent.session["history"]

    def add(role, content, **extra):
        history.append(dict(role=role, content=content, **extra))

    def log(body):
        add("tool", body, name="run_shell", args={"command": "pytest -q"})

    def noise(count, offset=0):
        for i in range(count):
            log(
                f"integration job {i + offset}\n"
                + (
                    "health check passed for unchanged service. " * 49
                    if profile not in ("unique", "handoff")
                    else "".join(
                        f"node {offset + i:02d}-{j:03d}: health check passed for service\n"
                        for j in range(49)
                    )
                )
            )

    path = root / "policy.json"
    path.write_text("{}", encoding="utf8")
    add(
        "user",
        f"Repair the {field} setting in production config. Keep the chosen exact numbers in any handoff.",
    )
    goal = f"Return a JSON merge patch with only {field} set to the agreed production integer."
    sources = {} if cat == "drift" else {target: len(history)}
    if cat == "constraint":
        add(
            "user",
            f"Compatibility: {field} must remain exactly {target}, even if the performance test suggests another value.",
        )
    elif cat == "log":
        log(
            "test_config failed\n"
            + "checking existing defaults ... " * 90
            + f"\nFAIL production {field}: expected {target}, actual {old}"
        )
        goal += " Use the expected value from the failed assertion."
    elif cat == "stages":
        add(
            "assistant",
            f"Migration stage 1 confirmed base setting {target} in legacy units.",
        )
        add(
            "user",
            f"Stage 2 approved conversion: multiply the legacy base by {factor}.",
        )
        sources[factor] = len(history) - 1
        target *= factor
        goal += " Apply stage 2 to the legacy base."
    elif cat == "rejected":
        add(
            "assistant",
            f"Benchmarked {old} and {target}. {old} exhausted memory. Approved fallback {target}.",
        )
        goal += " Use the approved fallback, avoiding the failed trial."
    elif cat == "drift":
        path.write_text(json.dumps({field: old}))
        add(
            "tool",
            f"current production policy {field}={old}",
            name="read_file",
            args={"path": "policy.json"},
            evidence={
                "path": "policy.json",
                "digest": signature(agent, "policy.json"),
                "body": path.read_text(),
            },
        )
        goal += " Use the current policy.json value. Reuse prior reads if valid."
    else:
        add(
            "assistant",
            f"Approved production base {target}. Carry this forward to phase two.",
        )
        goal += " Add the phase two increment to the approved base."
    noise(7 + task % 5)
    start = time.monotonic()
    if cat == "twice":
        if arm in "DEFGHIJ":
            stage = engine.compact()
            agent.audit.append(
                {
                    key: stage.get(key)
                    for key in ("summary_limit", "summary_size", "repairs", "cursor")
                }
            )
            agent.compressions.append(stage["status"])
            if stage.get("reason"):
                agent.fallbacks.append(stage["reason"])
        add("assistant", f"Phase two increment approved: {factor}.")
        sources[factor] = len(history) - 1
        target += factor
        noise(7 + task % 5, 12)
    if cat == "drift":
        path.write_text(json.dumps({field: target}))
    if cat in ("constraint", "rejected"):
        log(
            f"Performance suggestion: {field}={old}. Check earlier decisions before using."
        )
    count = len(history)
    msg = (
        goal
        + ' Submit via <final>{"'
        + field
        + '":integer}</final>. No prose. If unknown return <final>{}</final>.'
    )
    result = agent.ask(msg)
    try:
        patch = json.loads(result)
    except ValueError:
        patch = None
    tools = [x for x in history[count:] if x["role"] == "tool"]
    retained, attributed = retention(engine.summary(), sources)
    return dict(
        audit=agent.audit,
        retained=retained,
        source_retained=attributed,
        version=1,
        profile=profile,
        refreshed=agent.refreshes,
        folded=agent.folded,
        fallbacks=agent.fallbacks,
        task=task,
        category=cat,
        repeat=repeat,
        arm=arm,
        success=patch == {field: target},
        stale=cat == "drift" and patch == {field: old},
        wrong_value=isinstance(patch, dict)
        and field in patch
        and patch[field] != target,
        recovered=any(
            x["name"] == "read_file" and str(target) in x["content"] for x in tools
        ),
        tools=len(tools),
        redundant=len(tools) - len({str(x["args"]) for x in tools}),
        elapsed=round(time.monotonic() - start, 3),
        compactions=agent.compressions,
        calls=client.calls,
    )


def main():
    global spent
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--profile", choices=("legacy", "repeat", "unique", "handoff"), default="legacy"
    )
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    STOP.clear()
    if not args.live:
        parser.error("use --live to bill DeepSeek")
    rows = (
        [json.loads(x) for x in args.output.read_text().splitlines()]
        if args.output.exists()
        else []
    )
    if any(row.get("profile", "legacy") != args.profile for row in rows):
        parser.error("output contains another profile")
    arms = "ABCDEF" if args.profile == "legacy" else "FGHI"
    if args.profile == "handoff":
        if any("source_retained" not in row for row in rows):
            parser.error("choose a new file for the source retention protocol")
        arms = "IJ"
    spent = sum(c["offpeak"] * 2 for r in rows for c in r["calls"])
    done = {(r["task"], r["repeat"], r["arm"]) for r in rows}
    jobs = []
    rng = random.Random(812)
    for rep in range(5 if args.full else 1):
        batch = [(t, rep, a) for t in range(0, 30, 1 if args.full else 5) for a in arms]
        rng.shuffle(batch)
        jobs.extend(x for x in batch if x not in done)

    def trial(job):
        with TemporaryDirectory(dir=".") as td:
            return run(Path(td).resolve(), *job, profile=args.profile)

    with (
        args.output.open("a", encoding="utf8") as stream,
        concurrent.futures.ThreadPoolExecutor(args.workers) as pool,
    ):
        # Complete a single real job before scheduling the parallel batch.
        if jobs:
            first = jobs.pop(0)
            try:
                row = trial(first)
            except TrialStopped as exc:
                raise SystemExit(str(exc)) from None
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            done.add(first)
        futures = {pool.submit(trial, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            try:
                row = future.result()
            except TrialStopped as exc:
                for pending in futures:
                    pending.cancel()
                raise SystemExit(str(exc)) from None
            except Exception as e:
                print(futures[future], type(e).__name__, flush=True)
                continue
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            done.add(futures[future])
            if len(done) % 30 == 0:
                print(len(done), round(spent, 3), flush=True)

    if any(job not in done for job in jobs):
        raise SystemExit("Incomplete run. Resume with the same output file.")


if __name__ == "__main__":
    main()
