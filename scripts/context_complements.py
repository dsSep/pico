"""Measure complementary search evidence across order and clipping stages."""

import argparse
from itertools import permutations

from pico.log_focus import search_excerpt
from pico.token_budget import encoding_counter, excerpt


def cases():
    for symbol in ("checkout", "get"):
        facts = (
            f"src/cart.py:4:def {symbol}(total):",
            f"src/view.py:9:return {symbol}(amount)",
            f"tests/test_cart.py:7:assert {symbol}(42) == 41",
        )
        for order in permutations(facts):
            for repeats in (45, 160):
                padding = "src/data.py:5:# sample row\n" * repeats
                body = "START\n" + padding + "\n".join(order) + "\n" + padding + "END"
                yield body, f"repair {symbol} in src/cart.py", facts


def replay(body, focus):
    captured = search_excerpt(body, 3800, focus)
    sent = search_excerpt(captured, 1200, focus)
    assert sent.startswith("START") and sent.endswith("END")
    assert len(sent.encode()) <= len(excerpt(captured, 1200).encode())
    return sent


def conflicts():
    for symbol in ("checkout", "get"):
        primary = f"src/cart.py:4:def {symbol}(total):"
        other = f"src/legacy.py:5:def {symbol}(value):"
        call = f"src/old_view.py:9:return {symbol}(value)"
        for order in permutations((primary, other, call)):
            for repeats in (45, 160):
                padding = "src/data.py:5:# sample row\n" * repeats
                body = "START\n" + padding + "\n".join(order) + "\n" + padding + "END"
                yield body, f"repair {symbol} in src/cart.py", primary, call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoding", choices=("o200k_base", "cl100k_base"))
    args = parser.parse_args()
    count = (
        encoding_counter(args.encoding) if args.encoding else lambda s: len(s.encode())
    )
    visible = [0, 0, 0]
    complete = cost = trials = 0
    for body, focus, facts in cases():
        sent = replay(body, focus)
        for i, fact in enumerate(facts):
            visible[i] += fact in sent
        complete += all(f in sent for f in facts)
        cost += count(sent)
        trials += 1
    print("trials definition call assertion complete", args.encoding or "bytes")
    print(trials, *visible, complete, cost)
    retained = promoted = total = 0
    for body, focus, primary, call in conflicts():
        sent = replay(body, focus)
        retained += primary in sent
        promoted += call in sent
        total += 1
    print("conflicts primary ambiguous_call")
    print(total, retained, promoted)


if __name__ == "__main__":
    main()
