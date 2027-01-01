"""Compare automatic, forced and window-only replay using transmitted evidence."""

import argparse
import json
from types import SimpleNamespace

from pico.context_engine import ContextEngine
from pico.token_budget import encoding_counter
from scripts.context_endurance import ASSIGNMENT, INITIAL, fact, step


class Extractor:
    """Deterministic summary client. Has no access to history or expected values."""

    def __init__(self):
        self.prompts = []

    def complete(self, prompt, max_tokens):
        self.prompts.append(prompt)
        lines = iter(prompt.splitlines())
        prior = json.loads(next(s for s in lines if s.startswith('{"prior":')))["prior"]
        decisions = {f["text"].partition("=")[0]: f for f in prior.get("decisions", [])}
        goal = prior.get("goal")
        for line in lines:
            if line.startswith("Allowed refs:"):
                break
            ref, body = json.loads(line)
            header, _, value = body.partition("\n")
            if header != f"[{ref} user] {{}}":
                continue
            if value == "configure":
                goal = [fact(ref, value)]
            if ASSIGNMENT.fullmatch(value):
                decisions[value.partition("=")[0]] = fact(ref, value)
        return json.dumps(
            {
                "goal": goal,
                "decisions": list(decisions.values()),
                "next": [fact(ref, "verify")],
            }
        )


def measure(policy, repeats, window=4096, counter=None):
    if policy not in ("window", "auto", "forced"):
        raise ValueError(policy)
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
    hits = stale = calls = stale_calls = action_cost = summary_cost = 0
    for turn in range(1, 21):
        step(engine.history, expected, "transfer", turn, repeats)
        client = agent.model_client = Extractor()
        if policy == "forced":
            engine.compact()
        prompt, meta = engine.build("continue", auto=policy == "auto")
        assert meta["input_estimate"] <= engine.budget.limit
        wanted = {f["text"] for f in expected}
        observed = set(ASSIGNMENT.findall(prompt))
        hits += len(wanted & observed)
        stale += bool(observed - wanted)
        action_cost += meta["input_estimate"]
        for sent in client.prompts:
            cost = engine.budget.count(sent)
            assert cost <= engine.budget.limit
            summary_cost += cost
            calls += 1
            stale_calls += bool(
                set(ASSIGNMENT.findall(sent.replace("\\n", "\n"))) - wanted
            )
        if turn == 10:
            agent.session = json.loads(json.dumps(agent.session))
            engine = ContextEngine(agent, window, counter=counter)
    return {
        "hits": hits,
        "stale": stale,
        "calls": calls,
        "stale_calls": stale_calls,
        "action": action_cost,
        "summary": summary_cost,
        "total": action_cost + summary_cost,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", choices=("cl100k_base", "o200k_base"))
    parser.add_argument("--window", type=int, default=4096)
    args = parser.parse_args()
    count = encoding_counter(args.encoding) if args.encoding else None
    print(args.encoding or "UTF-8 bytes", args.window)
    print("repeats policy hits stale calls stale_calls action summary total")
    for repeats in (8, 32, 96):
        for policy in ("window", "auto", "forced"):
            result = measure(policy, repeats, args.window, count)
            print(repeats, policy, *result.values())


if __name__ == "__main__":
    main()
