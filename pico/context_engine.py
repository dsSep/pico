"""Assemble an active window without modifying the source event log."""
import json
import re

from .token_budget import TokenBudget, excerpt

RULE = re.compile(r"禁止|不得|不能|不允许|不要|必须|务必|保持|仅限|\b(never|must|keep|only|do not|don't)\b", re.I)


class ContextEngine:
    def __init__(self, agent, window, counter=None, notify=None):
        self.agent = agent
        self.budget = TokenBudget(window, agent.max_new_tokens, counter)
        self.notify = notify or (lambda msg: None)
        self.last = {}

    @property
    def state(self):
        return self.agent.session.setdefault("context_v2", {"pins": [], "cursor": 0})

    @property
    def history(self):
        return self.agent.session["history"]

    def pin(self, text):
        if text.strip() and text not in self.state["pins"]:
            self.state["pins"].append(text)
            self.agent.session_store.save(self.agent.session)

    def rules(self):
        # Only user-authored sentences can become rules. Later user corrections win.
        rules = list(self.state["pins"])
        for event in self.history:
            if event["role"] == "user":
                rules.extend(line.strip() for line in re.split(r"(?<=[。！？.!?])\s*|\n", event["content"])
                             if RULE.search(line))
        return list(dict.fromkeys(rules))

    def events(self):
        result = []
        for index in range(self.state["cursor"], len(self.history)):
            item = self.history[index]
            label = item.get("name", item["role"])
            args = json.dumps(item.get("args", {}), ensure_ascii=False)
            result.append((index, f"[{index} {label}] {excerpt(args, 500)}\n{item['content']}"))
        return result

    def baseline(self):
        parts = [self.agent.prefix]
        if self.rules():
            parts.append("Earlier user constraints (latest user corrections override):\n" + "\n".join(self.rules()))
        return parts

    def optional(self, request):
        agent = self.agent
        parts = []
        if agent.feature_enabled("memory"):
            parts.append(excerpt(agent.memory_text(), 1600))
            if agent.feature_enabled("relevant_memory"):
                notes = agent.memory.retrieval_candidates(request, limit=3)
                parts.extend(excerpt(n["text"], 400) for n in notes)
        return parts

    def build(self, request):
        budget = self.budget
        fixed = self.baseline()
        end = "Current user request:\n" + request
        events = self.events()
        if events and self.history[-1]["role"] == "user" and self.history[-1]["content"] == request:
            events.pop()
        optional = self.optional(request)

        def render(lines):
            return "\n\n".join([*fixed, *lines, end])

        budget.check(render([]))
        raw = render(optional + [line for _, line in events])
        selected = []
        for _, line in reversed(events):
            if budget.count(render([line, *selected])) > budget.limit:
                line = excerpt(line, 480)
                if budget.count(render([line, *selected])) > budget.limit:
                    break
            selected.insert(0, line)
        for part in optional:
            if budget.count(render([part, *selected])) <= budget.limit:
                selected.insert(0, part)
        prompt = render(selected)
        budget.check(prompt)
        self.last = {
            "input_estimate": budget.count(prompt), "input_limit": budget.limit,
            "candidate_tokens": budget.count(raw), "prompt_chars": len(prompt),
            "prompt_over_budget": False, "budget_reductions": [],
            "count_method": "tokenizer" if budget.counter else "estimated",
            "cursor": self.state["cursor"], "constraint_count": len(self.rules()),
        }
        return prompt, dict(self.last)
