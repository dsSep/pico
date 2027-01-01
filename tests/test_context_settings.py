"""Force repeated omissions to isolate what the runtime preserves."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pico import FakeModelClient
from pico.context_engine import ContextEngine

VALUES = ["database=sqlite", "timeout=347 ms", "api.version=v2", "batch_size=121"]


def fact(index, text):
    return {"refs": [index], "text": text}


def checkpoint(values=VALUES):
    history = [{"role": "user", "content": "set service options"}]
    history.extend({"role": "user", "content": v} for v in values)
    history.append({"role": "tool", "name": "search", "content": "x" * 1100})
    agent = SimpleNamespace(
        prefix="SYSTEM",
        workspace=SimpleNamespace(project_docs={}),
        feature_enabled=lambda _: False,
        session={"history": history},
        session_store=Mock(),
        max_new_tokens=512,
        redact_text=str,
        current_task_state=None,
    )
    engine = ContextEngine(agent, 4096)
    save(engine, [fact(i, v) for i, v in enumerate(values, 1)])
    return engine


def save(engine, decisions=(), padding=""):
    result = {
        "goal": [fact(0, "configure")],
        "next": [fact(len(engine.history) - 1, "test" + padding)],
        "decisions": list(decisions),
    }
    engine.agent.model_client = FakeModelClient([json.dumps(result)])
    attempt = engine.compact()
    assert attempt["status"] == "ok" and attempt["cursor"] == len(engine.history)
    assert len(engine.agent.model_client.prompts) == 1
    return attempt


def update(engine, *messages, decisions=(), padding=""):
    engine.history.extend({"role": "user", "content": text} for text in messages)
    engine.history.append({"role": "tool", "name": "search", "content": "log" * 350})
    return save(engine, decisions, padding)


@pytest.mark.parametrize("rounds", [2, 3, 4, 5])
def test_multiple_settings_survive_omission_and_resume(rounds):
    engine = checkpoint()
    for _ in range(rounds - 1):
        result = update(engine, "继续")
        engine.agent.session = json.loads(
            json.dumps(engine.agent.session_store.save.call_args.args[0])
        )
        engine = ContextEngine(engine.agent, 4096)
    assert result["carried_facts"] == 4
    assert sorted(
        (f["refs"][0], f["text"]) for f in engine.summary()["decisions"]
    ) == list(enumerate(VALUES, 1))
    prompt, meta = engine.build("continue")
    assert all(prompt.count(v) == 1 for v in VALUES)
    assert meta["input_estimate"] <= meta["input_limit"]


def test_new_value_shadows_only_its_own_key():
    engine = checkpoint()
    attempt = update(engine, "timeout=999 ms", decisions=[fact(6, "timeout=999 ms")])
    prompt = engine.build("continue")[0]
    assert attempt["carried_facts"] == 3
    assert "347" not in prompt and "999" in prompt
    assert all(v in prompt for v in VALUES if not v.startswith("timeout"))


@pytest.mark.parametrize(
    "message",
    [
        "reset all settings",
        "timeout=999 and reset everything",
        "timeout=999\ndatabase=mysql",
    ],
)
def test_ambiguous_change_stops_automatic_carry(message):
    engine = checkpoint()
    assert update(engine, message)["carried_facts"] == 0


def test_ignore_duplicate_and_replaced_sources():
    engine = checkpoint()
    engine.state["ignored"] = [VALUES[0]]
    engine.state["summary"]["excluded"] = [fact(2, VALUES[1])]
    attempt = update(engine, decisions=[fact(4, "new wording")])
    assert attempt["carried_facts"] == 1
    assert engine.summary()["decisions"] == [fact(4, "new wording"), fact(3, VALUES[2])]


def test_newest_first_in_tight_window():
    engine = checkpoint()
    result = update(engine, padding="x" * 530)
    assert 0 < result["carried_facts"] < 4
    assert engine.summary()["decisions"][0] == fact(4, VALUES[3])
    assert result["summary_size"] <= result["summary_limit"]


def test_settings_are_case_sensitive_and_allow_horizontal_whitespace():
    values = ["PORT=443", "port = 8080", "timeout\t=\t25 ms"]
    engine = checkpoint(values)
    assert update(engine)["carried_facts"] == 3
    assert engine.setting_key("host=two words") is None
    assert engine.setting_key("key=123 tms") is None


def test_change_hides_stale_value_before_next_compaction():
    engine = checkpoint()
    stored = json.dumps(engine.state["summary"])
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    prompt, _ = engine.build("timeout=999 ms")
    assert "timeout=347 ms" not in prompt
    assert prompt.count("timeout=999 ms") == 1
    assert all(v in prompt for v in VALUES if "timeout" not in v)
    assert json.dumps(engine.state["summary"]) == stored


def test_model_repeating_old_value_cannot_commit_it_again():
    # Both assignments must be in the payload for both references to be valid.
    engine = checkpoint([*VALUES, "timeout=999 ms"])
    result = engine.attempt
    assert result["status"] == "ok"
    assert "347" not in json.dumps(engine.state["summary"])
    assert "999" in engine.build("continue")[0]
    assert result["superseded_facts"] == 1
    assert result["summary_size"] == engine.budget.count(
        json.dumps(engine.state["summary"], ensure_ascii=False, separators=(",", ":"))
    )


def test_old_value_does_not_reappear_on_failed_summary():
    engine = checkpoint()
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    engine.agent.model_client = FakeModelClient(["{}"])
    cursor = engine.state["cursor"]
    assert engine.compact()["status"] == "fallback"
    assert engine.state["cursor"] == cursor
    assert "347" not in engine.build("continue")[0]
    assert "347" not in engine.agent.model_client.prompts[0]


def test_tool_output_cannot_cancel_a_user_setting():
    engine = checkpoint()
    engine.history.append(
        {"role": "tool", "name": "search", "content": "timeout=999 ms"}
    )
    assert "347" in engine.summary_text()


def test_hidden_reference_cannot_be_reused_by_the_model():
    engine = checkpoint()
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    engine.history.append({"role": "tool", "name": "search", "content": "log" * 350})
    engine.agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [fact(0, "configure")],
                    "next": [fact(7, "test")],
                    "decisions": [fact(2, VALUES[1]), fact(6, "timeout=999 ms")],
                }
            )
        ]
    )
    result = engine.compact()
    assert (result["status"], result["reason"]) == ("fallback", "unknown reference")
    assert "347" not in engine.build("continue")[0]


def test_only_literal_user_decisions_are_filtered():
    engine = checkpoint()
    engine.state["summary"]["decisions"].append(fact(5, "timeout=from-tool"))
    engine.state["summary"]["excluded"] = [fact(2, VALUES[1])]
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    data = engine.summary()
    assert fact(2, VALUES[1]) not in data["decisions"]
    assert fact(5, "timeout=from-tool") in data["decisions"]
    assert data["excluded"] == [fact(2, VALUES[1])]


@pytest.mark.parametrize(
    "value", ["timeout=999 ms", "api.version=v3", "database=mysql", "batch_size=256"]
)
def test_missed_correction_survives_three_rounds(value):
    engine = checkpoint()
    old = next(v for v in VALUES if v.split("=")[0] == value.split("=")[0])
    for i in range(3):
        result = update(engine, value if not i else "continue")
        prompt = engine.build("continue")[0]
        assert fact(6, value) in engine.summary()["decisions"]
        assert prompt.count(value) == 1 and old not in prompt
        assert result["summary_size"] <= result["summary_limit"]
        assert result.get("recovered_updates", 0) == int(i == 0)


def test_latest_of_two_omitted_updates_keeps_actual_source():
    engine = checkpoint()
    update(engine, "timeout=550 ms", "timeout=999 ms")
    assert fact(7, "timeout=999 ms") in engine.summary()["decisions"]
    assert "550" not in engine.summary_text() and "347" not in engine.summary_text()


@pytest.mark.parametrize(
    "reason", ["unknown", "ignored", "redacted", "excluded", "ambiguous", "rewritten"]
)
def test_do_not_infer_unconfirmed_setting_updates(reason):
    engine = checkpoint()
    text = "timeout=999 ms"
    prior = engine.state["summary"]
    if reason == "unknown":
        text = "new_key=999"
    elif reason == "ignored":
        engine.state["ignored"] = [text]
    elif reason == "redacted":
        engine.agent.redact_text = lambda s: s.replace("999", "[hidden]")
    elif reason == "excluded":
        prior["excluded"].append(prior["decisions"].pop(1))
    elif reason == "ambiguous":
        prior["excluded"].append(fact(2, VALUES[1]))
    elif reason == "rewritten":
        prior["decisions"][1]["text"] = "timeout=123"
    update(engine, text)
    assert "999" not in engine.summary_text()


def test_update_outside_sent_range_is_not_saved_early():
    engine = checkpoint()
    engine.history.extend(
        {"role": "tool", "name": "search", "content": "x" * 1200} for _ in range(4)
    )
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    engine.agent.model_client = FakeModelClient(
        [json.dumps({"goal": [fact(0, "configure")], "next": [fact(6, "test")]})]
    )
    result = engine.compact()
    assert result["status"] == "ok" and result["sent_until"] <= len(engine.history) - 1
    assert "999" not in engine.summary_text()
    assert "999" in engine.build("continue")[0]


def test_truncated_assignment_is_not_restored_from_raw_history():
    engine = checkpoint()
    engine.budget.limit = 6500
    message = " " * 1500 + "timeout=999 ms" + " " * 1500
    update(engine, message)
    assert "999" not in engine.agent.model_client.prompts[0]
    assert "999" not in engine.summary_text()


def test_redaction_of_packed_event_is_respected():
    engine = checkpoint()
    engine.agent.redact_text = lambda s: (
        s.replace("999", "[hidden]") if "Allowed refs:" in s else s
    )
    update(engine, "timeout=999 ms")
    assert "999" not in engine.agent.model_client.prompts[0]
    assert "999" not in engine.summary_text()


def test_auto_compaction_keeps_correction_after_resume():
    engine = checkpoint()
    engine.history.append({"role": "user", "content": "timeout=999 ms"})
    engine.history.extend(
        {"role": "tool", "name": "search", "content": "x" * 1060} for _ in range(4)
    )
    engine.agent.model_client = FakeModelClient(
        [json.dumps({"goal": [fact(0, "configure")], "next": [fact(7, "test")]})]
    )
    prompt, meta = engine.build("continue", auto=True)
    assert meta["compaction"]["status"] == "ok"
    assert meta["compaction"]["recovered_updates"] == 1
    assert "347" not in prompt and prompt.count("timeout=999 ms") == 1
    engine.agent.session = json.loads(
        json.dumps(engine.agent.session_store.save.call_args.args[0])
    )
    restored = ContextEngine(engine.agent, 4096)
    assert fact(6, "timeout=999 ms") in restored.summary()["decisions"]
    assert "999" in restored.build("continue")[0]
    assert len(engine.agent.model_client.prompts) == 1


def cite(engine, field, wording, *, correction=True, extra=None):
    if correction:
        engine.history.append({"role": "user", "content": "timeout=999 ms"})
    engine.history.append({"role": "tool", "name": "search", "content": "log" * 350})
    data = {
        "goal": [fact(0, "configure")],
        "next": [fact(len(engine.history) - 1, "test")],
    }
    data.setdefault(field, []).append(fact(6 if correction else 2, wording))
    data.update(extra or {})
    engine.agent.model_client = FakeModelClient([json.dumps(data)])
    result = engine.compact()
    assert len(engine.agent.model_client.prompts) == 1
    return result


@pytest.mark.parametrize("field", ["goal", "next", "completed"])
@pytest.mark.parametrize("correction", [True, False])
def test_citation_without_value_does_not_erase_setting(field, correction):
    engine = checkpoint()
    text = "timeout=999 ms" if correction else VALUES[1]
    result = cite(engine, field, "verify timeout", correction=correction)
    assert result["status"] == "ok"
    assert fact(6 if correction else 2, text) in engine.summary()["decisions"]
    assert result["recovered_citations"] == 1
    for _ in range(2):
        update(engine, "continue")
        prompt, _ = engine.build("continue")
        assert prompt.count(text) == 1


@pytest.mark.parametrize(
    "field,wording",
    [
        ("decisions", "choose a replacement"),
        ("excluded", "unsafe"),
        ("blockers", "not approved"),
        ("goal", "apply timeout=999 ms"),
        ("next", "verify 999 ms"),
        ("completed", "timeout = 999 ms"),
    ],
)
def test_citations_with_values_or_ambiguous_status_are_not_duplicated(field, wording):
    engine = checkpoint()
    result = cite(engine, field, wording)
    assert result["status"] == "ok"
    assert fact(6, "timeout=999 ms") not in engine.summary()["decisions"]
    assert not result.get("recovered_citations")


def test_other_sections_can_veto_generic_citation():
    engine = checkpoint()
    cite(engine, "next", "check settings", extra={"excluded": [fact(6, "rejected")]})
    assert fact(6, "timeout=999 ms") not in engine.summary()["decisions"]


@pytest.mark.parametrize(
    "correction,wrong",
    [
        (True, "timeout=998 ms"),
        (True, "timeout=999 s"),
        (False, "timeout=346 ms"),
        (False, "timeout=347 s"),
    ],
)
def test_conflicting_literal_never_replaces_checkpoint(correction, wrong):
    engine = checkpoint()
    before = json.dumps(engine.state)
    result = cite(engine, "decisions", wrong, correction=correction)
    assert (
        result["status"] == "fallback" and result["reason"] == "conflicting assignment"
    )
    assert json.dumps(engine.state) == before and result["committed_events"] == 0
    prompt, _ = engine.build("continue")
    assert wrong not in prompt and ("999 ms" if correction else "347 ms") in prompt
    assert wrong not in json.dumps(result)


def test_first_summary_with_wrong_user_value_is_rejected():
    engine = checkpoint()
    engine.state.update(cursor=0, summary={})
    engine.agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [fact(0, "configure")],
                    "next": [fact(5, "test")],
                    "decisions": [fact(2, "timeout=348 ms")],
                }
            )
        ]
    )
    result = engine.compact()
    assert result["status"] == "fallback" and engine.state["cursor"] == 0
    assert "timeout=347 ms" in engine.build("continue")[0]


@pytest.mark.parametrize(
    "wording", ["timeout = 999 ms", "timeout=999ms", "check timeout", "retries=2"]
)
def test_formatted_or_unrelated_decision_does_not_trigger_conflict(wording):
    engine = checkpoint()
    assert cite(engine, "decisions", wording)["status"] == "ok"


def test_multiple_sources_do_not_imply_a_single_literal():
    engine = checkpoint()
    result = cite(
        engine,
        "next",
        "verify",
        extra={"decisions": [{"text": "timeout=1000 ms", "refs": [0, 6]}]},
    )
    assert result["status"] == "ok"


def resume_saved(engine):
    engine.agent.session = json.loads(
        json.dumps(engine.agent.session_store.save.call_args.args[0])
    )
    return ContextEngine(engine.agent, 4096)


@pytest.mark.parametrize("field", ["goal", "next", "completed"])
@pytest.mark.parametrize(
    "wording",
    [
        "apply timeout=999 ms",
        "verify 999 ms",
        "timeout = 999 ms",
        "验证 timeout=999 ms",
    ],
)
def test_task_value_survives_next_omission_without_duplicates(field, wording):
    engine = checkpoint()
    result = cite(engine, field, wording)
    assert result["status"] == "ok"
    assert engine.build("continue")[0].count("999 ms") == 1
    assert fact(6, "timeout=999 ms") not in engine.summary()["decisions"]
    engine = resume_saved(engine)
    for _ in range(3):
        update(engine, "continue")
        assert fact(6, "timeout=999 ms") in engine.summary()["decisions"]
        assert engine.build("continue")[0].count("999 ms") == 1
        assert "347" not in engine.summary_text()


@pytest.mark.parametrize(
    "wording",
    [
        "reject timeout=999 ms",
        "verify 1999 ms?",
        "apply timeout=999 ms?",
        "verify retries=999 ms",
        "verify 999 ms later",
    ],
)
def test_uncertain_task_does_not_create_a_decision(wording):
    engine = checkpoint()
    cite(engine, "next", wording)
    update(engine, "continue")
    assert "999" not in engine.summary_text()


@pytest.mark.parametrize(
    "change", ["role", "edit", "ignore", "cancel", "rejected", "multiple"]
)
def test_task_link_is_revocable(change):
    engine = checkpoint()
    extra = {}
    if change == "rejected":
        extra["excluded"] = [fact(6, "reject")]
    if change == "multiple":
        extra["next"] = [{"text": "verify 999 ms", "refs": [0, 6]}]
    cite(engine, "next", "verify 999 ms", extra=extra)
    if change == "edit":
        engine.history[6]["content"] = "port=999 ms"
    if change == "role":
        engine.history[6]["role"] = "tool"
    if change == "ignore":
        engine.state["ignored"] = ["timeout=999 ms"]
    update(engine, "reset all settings" if change == "cancel" else "continue")
    assert "999" not in engine.summary_text()


def test_link_moves_again_and_commits_atomically():
    engine = checkpoint()
    cite(engine, "next", "verify 999 ms")
    assert engine.state["setting_links"] == [[6, "timeout"]]
    engine.history.append({"role": "tool", "name": "search", "content": "ok" * 600})
    engine.agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [fact(0, "configure"), fact(6, "timeout=999 ms")],
                    "next": [fact(8, "check")],
                }
            )
        ]
    )
    assert engine.compact()["status"] == "ok"
    assert engine.state["setting_links"] == [[6, "timeout"]]
    saved = json.dumps(engine.state)
    engine.agent.session_store.save.side_effect = OSError("disk full")
    with pytest.raises(OSError):
        update(engine, "continue")
    assert json.dumps(engine.state) == saved
    engine.agent.session_store.save.side_effect = None
    save(engine)
    assert "setting_links" not in engine.state
    assert fact(6, "timeout=999 ms") in engine.summary()["decisions"]


def test_link_cannot_bypass_new_redaction():
    engine = checkpoint()
    cite(engine, "next", "verify 999 ms")
    engine.agent.redact_text = lambda s: s.replace("999", "[hidden]")
    update(engine, "continue")
    assert "999" not in engine.summary_text()


@pytest.mark.parametrize("field", ["goal", "next", "completed"])
def test_replaced_task_value_hidden_before_and_after_fallback(field):
    engine = checkpoint()
    cite(engine, field, "apply timeout=999 ms")
    engine = resume_saved(engine)
    stored = json.dumps(engine.state)
    engine.history.append({"role": "user", "content": "timeout=777 ms"})
    prompt, _ = engine.build("timeout=777 ms")
    assert "999" not in prompt and prompt.count("777") == 1
    engine.agent.model_client = FakeModelClient(["{}"])
    assert engine.compact()["status"] == "fallback"
    assert "999" not in engine.agent.model_client.prompts[0]
    assert "999" not in engine.summary_text()
    assert json.dumps(engine.state) == stored
    engine.history.append({"role": "tool", "name": "search", "content": "log" * 350})
    save(engine)
    assert fact(8, "timeout=777 ms") in engine.summary()["decisions"]
    assert "999" not in engine.summary_text()


def test_task_link_does_not_weaken_literal_conflict_check():
    engine = checkpoint()
    cite(engine, "next", "verify 999 ms")
    engine.history.append({"role": "tool", "name": "search", "content": "x" * 1200})
    engine.agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [fact(0, "configure")],
                    "next": [fact(8, "check")],
                    "decisions": [fact(6, "timeout=999 s")],
                }
            )
        ]
    )
    result = engine.compact()
    assert (
        result["status"] == "fallback" and result["reason"] == "conflicting assignment"
    )
    assert "999 s" not in engine.summary_text()


@pytest.mark.parametrize("change", ["redact", "ignore", "role", "edit"])
def test_invalidated_link_is_hidden_on_read(change):
    engine = checkpoint()
    cite(engine, "next", "verify 999 ms")
    if change == "redact":
        engine.agent.redact_text = lambda s: s.replace("999", "[hidden]")
    elif change == "ignore":
        engine.state["ignored"] = ["timeout=999 ms"]
    elif change == "role":
        engine.history[6]["role"] = "assistant"
    else:
        engine.history[6]["content"] = "port=999 ms"
    assert "999" not in engine.summary_text()
    assert "999" not in engine.build("inspect")[0]


def test_task_links_round_trip_through_session_store(tmp_path):
    from pico import SessionStore

    engine = checkpoint()
    store = SessionStore(tmp_path)
    engine.agent.session_store = store
    engine.agent.session["id"] = "task"
    cite(engine, "completed", "apply timeout=999 ms")
    engine.agent.session = store.load("task")
    assert engine.agent.session["context_v2"]["setting_links"] == [[6, "timeout"]]
    engine = ContextEngine(engine.agent, 4096)
    update(engine, "continue")
    state = store.load("task")["context_v2"]
    assert "setting_links" not in state
    assert fact(6, "timeout=999 ms") in state["summary"]["decisions"]


@pytest.mark.parametrize("field", ["goal", "next", "completed"])
@pytest.mark.parametrize(
    "wording", ["apply timeout=999 s", "验证 timeout=998 ms", "timeout = 999 s"]
)
def test_exact_action_cannot_change_user_assignment(field, wording):
    engine = checkpoint()
    before = json.dumps(engine.state)
    result = cite(engine, field, wording)
    assert (
        result["status"] == "fallback" and result["reason"] == "conflicting assignment"
    )
    assert result["committed_events"] == 0 and json.dumps(engine.state) == before
    prompt, _ = engine.build("continue")
    assert "timeout=999 ms" in prompt and wording not in prompt


@pytest.mark.parametrize(
    "wording",
    [
        "compare timeout=998 ms vs 999 ms",
        "verify retries=998",
        "check timeout=999ms if enabled",
        "avoid timeout=100 s",
    ],
)
def test_task_validation_does_not_infer_prose_or_other_keys(wording):
    engine = checkpoint()
    assert cite(engine, "next", wording)["status"] == "ok"
    assert "setting_links" not in engine.state


def test_unit_spacing_keeps_verified_task_across_compression():
    engine = checkpoint()
    assert cite(engine, "next", "check timeout=999ms")["status"] == "ok"
    update(engine, "continue")
    assert fact(6, "timeout=999 ms") in engine.summary()["decisions"]


def test_action_word_can_also_be_a_setting_name():
    engine = checkpoint(["set = 1"])
    engine.history.append({"role": "tool", "name": "search", "content": "log" * 350})
    engine.agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [fact(0, "configure")],
                    "next": [fact(3, "test")],
                    "decisions": [fact(1, "set = 2")],
                }
            )
        ]
    )
    assert engine.compact()["reason"] == "conflicting assignment"


@pytest.mark.parametrize(
    "wording", ["verify 999 s", "验证 999s", "verify 1999 ms", "apply 100ms"]
)
def test_bare_duration_conflict_does_not_reach_active_prompt(wording):
    engine = checkpoint()
    result = cite(engine, "next", wording)
    assert (
        result["status"] == "fallback" and result["reason"] == "conflicting assignment"
    )
    prompt, _ = engine.build("continue")
    assert wording not in prompt and "timeout=999 ms" in prompt


@pytest.mark.parametrize("wording", ["verify 999ms", "验证 999 ms", "check 999   ms"])
def test_bare_duration_spacing_preserves_source(wording):
    engine = checkpoint()
    assert cite(engine, "next", wording)["status"] == "ok"
    assert engine.build("continue")[0].count("999") == 1
    update(engine, "continue")
    assert fact(6, "timeout=999 ms") in engine.summary()["decisions"]


@pytest.mark.parametrize(
    "wording", ["verify 999 MB", "999 s", "verify 999 s under load", "avoid 999 s"]
)
def test_unrelated_units_and_prose_do_not_trigger_duration_conflict(wording):
    engine = checkpoint()
    assert cite(engine, "next", wording)["status"] == "ok"
    assert "setting_links" not in engine.state


@pytest.mark.parametrize(
    "original,wording",
    [
        ("1000 ms", "verify 1 s"),
        ("1s", "check 1000ms"),
        ("3000ms", "apply timeout=3s"),
        ("0 s", "verify 0ms"),
        ("001 s", "timeout=1000 ms"),
    ],
)
def test_equivalent_duration_reuses_user_units(original, wording):
    value = "timeout=" + original
    engine = checkpoint(["database=sqlite", value, "api.version=v2", "batch_size=121"])
    result = cite(engine, "next", wording, correction=False)
    assert result["status"] == "ok"
    assert fact(2, value) not in engine.summary()["decisions"]
    update(engine, "continue")
    assert fact(2, value) in engine.summary()["decisions"]


@pytest.mark.parametrize("wording", ["verify 1s", "timeout=001 s", "check 0ms"])
def test_duration_conversion_never_rounds(wording):
    engine = checkpoint()
    assert cite(engine, "next", wording)["reason"] == "conflicting assignment"


def rejected_checkpoint():
    engine = checkpoint()
    engine.state.update(cursor=0, summary={})
    engine.history[-1]["content"] = "x"
    engine.agent.model_client = FakeModelClient(
        [
            json.dumps(
                {
                    "goal": [fact(0, "configure")],
                    "next": [fact(5, "check")],
                    "decisions": [fact(i, v) for i, v in enumerate(VALUES, 1)],
                }
            )
        ]
    )
    before = json.dumps(engine.agent.session)
    result = engine.compact()
    assert result["reason"] == "no gain"
    assert json.dumps(engine.agent.session) == before
    return engine


@pytest.mark.parametrize(
    "change", ["none", "role", "edit", "redact", "ignore", "reset", "supersede"]
)
def test_rejected_candidate_never_overrides_active_history(change):
    engine = rejected_checkpoint()
    if change == "role":
        engine.history[2]["role"] = "tool"
    elif change == "edit":
        engine.history[2]["content"] = "timeout=777 ms"
    elif change == "redact":
        engine.agent.redact_text = lambda s: s.replace("347", "[hidden]")
    elif change == "ignore":
        engine.state["ignored"] = [VALUES[1]]
    elif change == "reset":
        engine.reset()
    update(engine, "timeout=777 ms" if change == "supersede" else "continue")
    assert ("347" in engine.summary_text()) == (change == "none")
    if change == "edit":
        assert "777" not in engine.summary_text()
    if change == "reset":
        assert not engine.summary()["decisions"]


def test_active_replacements_preserve_history_ids_and_recheck_edits():
    engine = checkpoint()
    start = len(engine.history)
    old = {"role": "user", "content": "port=8080"}
    new = {"role": "user", "content": "port = 8081"}
    engine.history.extend([old, {"role": "user", "content": "continue"}, new])
    events = engine.events()
    assert events[0] == (start, f"[{start} superseded]")
    assert events[-1][1].endswith("port = 8081")
    assert old["content"] == "port=8080"
    new["content"] = "Port = 8081"
    assert engine.events()[0][1].endswith("port=8080")
    new["content"] = "port = 8081"
    engine.adaptive_handoff = False
    assert engine.events()[0][1].endswith("port=8080")


@pytest.mark.parametrize(
    "role, text",
    [
        ("tool", "port=80"),
        ("assistant", "port=80"),
        ("user", "port==80"),
        ("user", "do not set port=80"),
        ("user", "port=80\nflag=true"),
    ],
)
def test_only_literal_user_settings_supersede(role, text):
    engine = checkpoint()
    engine.history.extend(
        [
            {"role": "user", "content": "port=8080"},
            {"role": role, "content": text},
        ]
    )
    assert engine.events()[0][1].endswith("port=8080")


def test_new_task_keeps_previous_settings_visible():
    engine = checkpoint()
    for text in ("port=8080", "configure the other service", "port=9000"):
        engine.history.append({"role": "user", "content": text})
    assert engine.events()[0][1].endswith("port=8080")
