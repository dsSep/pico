"""Offline forced-compaction replay. Run python -m scripts.context_endurance."""

import argparse
import json
import re
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from pico import FakeModelClient, compactor
from pico.context_engine import ContextEngine
from pico.token_budget import encoding_counter

ARMS = ("full", "no_carry", "no_links", "no_validation", "no_filter", "window")
SCENARIOS = ("faithful", "omit", "transfer", "conflict")
INITIAL = ("database=sqlite", "api.version=v2", "batch_size=121", "timeout=347 ms")
ASSIGNMENT = re.compile(
    r"(?<![\w.])(?:database|api\.version|batch_size|timeout)=[\w.]+(?: (?:ms|s))?(?!\w)"
)


def ablate(arm):
    if arm == "no_validation":
        return patch.object(compactor, "validate_decision_values", lambda *_: None)
    if arm in ("window", "no_filter"):
        # Preserve the original raw-window control across policy changes.
        overrides = {"hide_superseded": lambda self, events: None}
        if arm == "no_filter":
            overrides["current_decisions"] = lambda self, data, *_: data
        return patch.multiple(ContextEngine, **overrides)
    if arm in ("no_carry", "no_links"):
        original = compactor.carry_user_fact

        def carry(engine, summary, before, manual, sent, links):
            if arm == "no_carry":
                return summary
            return original(engine, summary, before, manual, sent, [])

        return patch.object(compactor, "carry_user_fact", carry)
    if arm not in ARMS:
        raise ValueError(arm)
    return nullcontext()


def fact(ref, text):
    return {"text": text, "refs": [ref]}


def step(history, expected, scenario, turn, repeats):
    changed = turn in (4, 9, 14, 19) and scenario in ("transfer", "conflict")
    if changed:
        expected[-1] = fact(len(history), f"timeout={400 + turn} ms")
        request = expected[-1]["text"]
    else:
        request = "continue"
    history.append({"role": "user", "content": request})
    history.append(
        {
            "role": "tool",
            "name": "search",
            "content": f"log {turn} " + "inspect module output " * repeats,
        }
    )
    summary = {
        "goal": [fact(0, "configure")],
        "next": [fact(len(history) - 1, "verify")],
    }
    if turn == 1 or scenario == "faithful":
        summary["decisions"] = expected
    elif changed:
        value = expected[-1]["text"]
        action = "apply " + (
            value if scenario == "transfer" else value.replace(" ms", " s")
        )
        summary["next"].append(fact(expected[-1]["refs"][0], action))
    return json.dumps(summary)


def replay(arm, scenario, window=4096, counter=None, repeats=32):
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    history = [{"role": "user", "content": text} for text in ("configure", *INITIAL)]
    expected = [fact(i, v) for i, v in enumerate(INITIAL, 1)]
    agent = SimpleNamespace(
        max_new_tokens=768,
        session={"history": history},
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        session_store=SimpleNamespace(save=lambda _: None),
        redact_text=str,
        current_task_state=None,
    )
    engine = ContextEngine(agent, window, counter=counter)
    rows = []
    with ablate(arm):
        for turn in range(1, 21):
            reply = step(engine.history, expected, scenario, turn, repeats)
            client = agent.model_client = FakeModelClient([reply])
            result = engine.compact() if arm != "window" else {"status": "window"}
            prompt, meta = engine.build("continue")
            assert meta["input_estimate"] <= engine.budget.limit
            assert all(
                engine.budget.count(p) <= engine.budget.limit for p in client.prompts
            )
            wanted = {f["text"] for f in expected}
            observed = set(ASSIGNMENT.findall(prompt))
            rows.append(
                {
                    "turn": turn,
                    "correct": len(wanted & observed),
                    "wrong": int(bool(observed - wanted)),
                    "calls": len(client.prompts),
                    "summary_input": sum(
                        engine.budget.count(p) for p in client.prompts
                    ),
                    "action_input": meta["input_estimate"],
                    "fallback": int(result["status"] == "fallback"),
                    "reason": result.get("reason"),
                }
            )
            if turn == 10:
                agent.session = json.loads(json.dumps(agent.session))
                engine = ContextEngine(agent, window, counter=counter)
    return rows


def totals(rows):
    return {
        key: sum(row[key] for row in rows)
        for key in (
            "correct",
            "wrong",
            "calls",
            "summary_input",
            "action_input",
            "fallback",
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", choices=("cl100k_base", "o200k_base"))
    parser.add_argument("--window", type=int, default=4096)
    parser.add_argument(
        "--repeats", type=int, default=32, help="Tool log length in repeated phrases."
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    count = encoding_counter(args.encoding) if args.encoding else None
    print(
        "unit",
        args.encoding or "UTF-8 bytes",
        "window",
        args.window,
        "repeats",
        args.repeats,
    )
    print("arm scenario correct wrong calls summary_input action_input fallback")
    for arm in ARMS:
        all_rows = []
        for scenario in SCENARIOS:
            rows = replay(arm, scenario, args.window, count, args.repeats)
            all_rows.extend(rows)
            print(arm, scenario, *totals(rows).values())
        print(arm, "ALL", *totals(all_rows).values(), flush=True)


if __name__ == "__main__":
    main()
