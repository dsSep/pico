"""Paired inference with tasks, not individual samples, as the resampling unit."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from .context_trials import CATEGORIES

ARMS = "ABCDEF"
PAIRS = ("FA", "FB", "CB", "DC", "ED", "FE")


def signed_rank(values):
    """Exact two-sided Wilcoxon conditional on the nonzero absolute ranks, with midranks."""
    values = [round(x, 8) for x in values if abs(x) > 1e-8]
    sizes = [abs(x) for x in values]
    counts = Counter({0: 1})
    obs = 0
    for x in values:
        rank = 1 + sum(t < abs(x) for t in sizes) + sum(t <= abs(x) for t in sizes)
        if x > 0:
            obs += rank
        counts.update({k + rank: n for k, n in counts.items()})
    return min(
        1,
        2
        * sum(n for k, n in counts.items() if k <= min(obs, max(counts) - obs))
        / 2 ** len(values),
    )


def holm(p):
    running = 0
    out = {}
    for i, key in enumerate(sorted(p, key=p.get)):
        running = max(running, min(1, (len(p) - i) * p[key]))
        out[key] = running
    return out


def analyze(rows):
    profiles = {r.get("profile", "legacy") for r in rows}
    if len(profiles) != 1 or not profiles <= {"legacy", "repeat", "unique", "handoff"}:
        raise ValueError("mixed or unknown profiles")
    followup = profiles != {"legacy"}
    arms = "FGHI" if followup else ARMS
    pairs = ("IF", "GF", "HF", "IG", "IH") if followup else PAIRS
    if profiles == {"handoff"}:
        arms, pairs = "IJ", ("JI",)
    if followup:
        for row in rows:
            requests = sum(c["compact"] for c in row["calls"])
            if requests != len(row["compactions"]) or (
                row["category"] == "twice" and not row["calls"][0]["compact"]
            ):
                raise ValueError("missing or unaccounted handoff")
    data = {(r["task"], r["arm"], r["repeat"]): r for r in rows}
    expected = {(i, a, j) for i in range(30) for a in arms for j in range(5)}
    if len(rows) != len(expected) or data.keys() != expected:
        raise ValueError("incomplete or duplicate trial matrix")
    calls = [c for row in rows for c in row["calls"]]
    if len({c["id"] for c in calls}) != len(calls) or any(
        not row["calls"] for row in rows
    ):
        raise ValueError("duplicate calls or empty trace")
    if any(row["category"] != CATEGORIES[row["task"] // 5] for row in rows):
        raise ValueError("inconsistent task label")
    result = {}
    measures = {}
    for a in arms:
        group = [data[i, a, j] for i in range(30) for j in range(5)]
        calls = [c for r in group for c in r["calls"]]
        n = sum(r["success"] for r in group)
        counts = Counter(x for r in group for x in r["compactions"])
        cost = sum(c["offpeak"] for c in calls) * (2 if followup else 1)

        def tokens(c):
            return c["input_tokens"] + c["output_tokens"]

        result[a] = dict(
            success=n,
            calls=len(calls),
            compactions=dict(counts),
            category=[
                sum(r["success"] for r in group if r["category"] == cat)
                for cat in CATEGORIES
            ],
            stale=sum(r["stale"] for r in group),
            wrong_constraint=sum(r["wrong_value"] for r in group[:25]),
            recovered=sum(r["recovered"] for r in group if r["category"] == "drift"),
            twice=sum(r["compactions"].count("ok") >= 2 for r in group),
            tools=sum(r["tools"] for r in group),
            redundant=sum(r["redundant"] for r in group),
            inputs=sum(c["input_tokens"] for c in calls),
            outputs=sum(c["output_tokens"] for c in calls),
            cached=sum(c["cached_tokens"] for c in calls),
            compact_tokens=sum(tokens(c) for c in calls if c["compact"]),
            tokens=round(sum(map(tokens, calls)) / 150, 1),
            seconds=round(mean(r["elapsed"] for r in group), 2),
            cny=round(cost, 5),
            per_success=round(cost / n, 6) if n else None,
        )
        if followup:
            result[a].update(
                refreshed=sum(r["refreshed"] for r in group),
                saved_estimate=sum(r["folded"] for r in group),
                fallback_reasons=dict(
                    Counter(x for r in group for x in r["fallbacks"])
                ),
            )
        if profiles == {"handoff"}:
            if any(len(r["audit"]) != len(r["compactions"]) for r in group):
                raise ValueError("incomplete audit")
            if all("carried_facts" in audit for row in rows for audit in row["audit"]):
                result[a]["carried_facts"] = sum(
                    audit["carried_facts"] or 0
                    for row in group
                    for audit, status in zip(row["audit"], row["compactions"])
                    if status == "ok"
                )
            if all("source_retained" in row for row in rows):
                for row in group:
                    if any(
                        (
                            value is not None
                            if row["category"] == "drift"
                            else type(value) is not bool
                        )
                        for value in (row["source_retained"], row["retained"])
                    ):
                        raise ValueError("inconsistent retention denominator")
                result[a]["source_retained"] = sum(
                    r["source_retained"] is True for r in group
                )
            elif any("source_retained" in row for row in rows):
                raise ValueError("mixed retention protocols")
            result[a].update(
                retained=sum(r["retained"] is True for r in group),
                checked=sum(r["retained"] is not None for r in group),
                repaired=sum(
                    bool(x["repairs"]) and status == "ok"
                    for r in group
                    for x, status in zip(r["audit"], r["compactions"])
                ),
            )
        for r in group:
            r["tokens"] = sum(map(tokens, r["calls"]))
        for metric in ("success", "tokens", "tools"):
            measures[a, metric] = [
                sum(data[i, a, j][metric] for j in range(5)) / 5 for i in range(30)
            ]
    tests = {}
    for metric in ("success", "tokens", "tools"):
        ps = {}
        tests[metric] = {}
        for pair in pairs:
            diff = [
                round(x - y, 6)
                for x, y in zip(measures[pair[0], metric], measures[pair[1], metric])
            ]
            ps[pair] = signed_rank(diff)
            entry = {"delta": mean(diff), "p": ps[pair]}
            if metric == "success":
                rng = random.Random(151)
                boots = sorted(sum(rng.choices(diff, k=30)) / 30 for _ in range(10000))
                by_template = [mean(diff[i : i + 5]) for i in range(0, 30, 5)]
                # Secondary paired binary check: a task passes if at least three runs pass.
                left, right = ([v >= 0.6 for v in measures[a, metric]] for a in pair)
                wins = sum(x and not y for x, y in zip(left, right))
                losses = sum(y and not x for x, y in zip(left, right))
                discordant = wins + losses
                p = min(
                    1,
                    2
                    * sum(
                        math.comb(discordant, i) for i in range(min(wins, losses) + 1)
                    )
                    / 2**discordant,
                )
                entry.update(wins=wins, losses=losses, mcnemar=p)
                entry.update(
                    ci=[boots[250], boots[9749]], template_p=signed_rank(by_template)
                )
            tests[metric][pair] = entry
        for key, p in holm(ps).items():
            tests[metric][key]["holm"] = p
    for name in ("mcnemar", "template_p"):
        for pair, adjusted in holm(
            {pair: t[name] for pair, t in tests["success"].items()}
        ).items():
            tests["success"][pair][name + "_holm"] = adjusted
    return dict(arms=result, tests=tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            analyze([json.loads(s) for s in args.input.read_text().splitlines()]),
            indent=2,
        )
    )
