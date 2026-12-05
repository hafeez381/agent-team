"""One small test per rule of the parse_tool_calls and run_agent docstrings, with a scripted fake model."""
import json

import pytest

from pa4 import agent
from pa4.agent import NUDGE_CUT_OFF, NUDGE_UNVERIFIED, parse_tool_calls, run_agent
from pa4.llm import ScriptedLLM, reply

GREEN = "passed: 3, failed: 0, errors: 0"
RED = "passed: 2, failed: 1, errors: 0\nFAILED test_x"


class FakeTools:
    """Tool box with canned results: results[name] is a string or a list consumed one per call."""

    names = ["list_files", "edit_file", "run_tests", "boom"]
    specs = [{"type": "function", "function": {"name": n}} for n in names]

    def __init__(self, **results):
        self.results = {k: list(v) if isinstance(v, list) else v for k, v in results.items()}
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        if name == "boom":
            raise RuntimeError("kaboom")
        r = self.results.get(name, "ok")
        return r.pop(0) if isinstance(r, list) else r


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    # keep these tests independent of tools/context/tasks implementations
    monkeypatch.setattr(agent, "truncate_output", lambda t, n=4000: t if len(t) <= n else t[:n])
    monkeypatch.setattr(agent, "is_solved", lambda d: False)


@pytest.fixture
def task(tmp_path):
    d = tmp_path / "mytask"
    d.mkdir()
    (d / "ISSUE.md").write_text("it is broken")
    return d


def tool_msgs(r):
    return [m for m in r["messages"] if m["role"] == "tool"]


# parse_tool_calls ------------------------------------------------------------------------------------------
def test_parse_valid_empty_and_missing():
    msg = {"tool_calls": [{"id": "a", "name": "x", "arguments": '{"k": 1}'},
                          {"id": "", "name": "y", "arguments": "  "},
                          {"name": "z", "arguments": ""}]}
    assert parse_tool_calls(msg) == [
        {"id": "a", "name": "x", "args": {"k": 1}, "error": None},
        {"id": "call_1", "name": "y", "args": {}, "error": None},
        {"id": "call_2", "name": "z", "args": {}, "error": None}]
    assert parse_tool_calls({}) == [] and parse_tool_calls({"tool_calls": None}) == []


def test_parse_errors():
    bad, lst = parse_tool_calls({"tool_calls": [{"id": "a", "name": "x", "arguments": "{oops"},
                                                {"id": "b", "name": "x", "arguments": "[1]"}]})
    assert bad["args"] is None and bad["error"].startswith("arguments were not valid JSON")
    assert lst["args"] is None and lst["error"].startswith("arguments must be a JSON object")


# run_agent: setup and messages -----------------------------------------------------------------------------
def test_setup_user_extra_and_default_message_format(task):
    llm = ScriptedLLM([reply(None, [("list_files", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(), verify=False, user_extra="extra")
    assert r["messages"][1] == {"role": "user", "content": "Fix this issue.\n\nit is broken\n\nextra"}
    a = r["messages"][2]
    assert a["content"] == "" and a["tool_calls"] == [
        {"id": "call_0_list_files", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}]
    assert "tool_calls" not in r["messages"][-1]
    assert llm.requests[0][1] == FakeTools.specs
    r2 = run_agent(task, ScriptedLLM([reply("x")]), FakeTools(), verify=False)
    assert r2["messages"][1]["content"] == "Fix this issue.\n\nit is broken"


def test_raw_invalid_arguments_kept_and_answered(task):
    llm = ScriptedLLM([reply(None, [("list_files", "{oops")]), reply("done")])
    r = run_agent(task, llm, FakeTools(), verify=False)
    assert r["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{oops"
    assert tool_msgs(r)[0]["content"].startswith("ERROR: arguments were not valid JSON")
    assert r["malformed_calls"] == 1 and r["tool_errors"] == 1 and r["tool_calls"] == 1


def test_unknown_tool_and_raising_tool(task):
    llm = ScriptedLLM([reply(None, [("nope", {}), ("boom", {}), ("list_files", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(), verify=False)
    t = tool_msgs(r)
    assert [m["tool_call_id"] for m in t] == ["call_0_nope", "call_1_boom", "call_2_list_files"]
    assert t[0]["content"] == "ERROR: unknown tool 'nope'. Available tools: list_files, edit_file, run_tests, boom"
    assert t[1]["content"] == "ERROR: RuntimeError: kaboom"
    assert r["tool_calls"] == 3 and r["tool_errors"] == 2 and r["malformed_calls"] == 0


def test_tool_output_truncated(task, monkeypatch):
    seen = []
    monkeypatch.setattr(agent, "truncate_output", lambda t, n: seen.append(n) or "short")
    llm = ScriptedLLM([reply(None, [("list_files", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(list_files="x" * 99), verify=False, max_tool_chars=10)
    assert seen == [10] and tool_msgs(r)[0]["content"] == "short"


def test_none_content_stored_empty(task):
    r = run_agent(task, ScriptedLLM([reply(None)]), FakeTools(), verify=False)
    assert r["messages"][-1] == {"role": "assistant", "content": ""}


# stopping and bookkeeping ----------------------------------------------------------------------------------
def test_max_steps(task):
    r = run_agent(task, ScriptedLLM([reply(None, [("list_files", {})])]), FakeTools(), max_steps=4)
    assert r["stop"] == "max_steps" and r["steps"] == 4 and r["tool_calls"] == 4


def test_usage_counted(task):
    llm = ScriptedLLM([reply(None, [("list_files", {})], prompt_tokens=10, completion_tokens=1),
                       reply(None, [("list_files", {})], prompt_tokens=20, completion_tokens=2),
                       reply("d", prompt_tokens=30, completion_tokens=3)])
    r = run_agent(task, llm, FakeTools(), verify=False)
    assert (r["prompt_tokens"], r["completion_tokens"], r["steps"]) == (60, 6, 3)


def test_token_budget_boundary_is_inclusive_and_checked_before_call(task):
    llm = ScriptedLLM([reply(None, [("list_files", {})], prompt_tokens=80, completion_tokens=20)])
    r = run_agent(task, llm, FakeTools(), max_tokens=100)
    assert r["stop"] == "token_budget" and r["steps"] == 1 and len(llm.requests) == 1
    llm = ScriptedLLM([reply(None, [("list_files", {})], prompt_tokens=80, completion_tokens=19),
                       reply("d", prompt_tokens=1, completion_tokens=0)])
    assert run_agent(task, llm, FakeTools(), max_tokens=100, verify=False)["steps"] == 2


def test_llm_error_does_not_count_a_step(task):
    def f(messages, tools):
        if len(messages) > 3:
            raise ConnectionError("down")
        return reply(None, [("list_files", {})])

    r = run_agent(task, f, FakeTools())
    assert r["stop"] == "llm_error" and r["steps"] == 1


def test_record_is_json_serialisable_and_solved_checked_once(task, monkeypatch):
    calls = []
    monkeypatch.setattr(agent, "is_solved", lambda d: calls.append(d) or True)
    r = run_agent(task, ScriptedLLM([reply(None, [("list_files", {})]), reply("d")]), FakeTools(), verify=False)
    json.dumps(r)
    assert r["task"] == "mytask" and r["solved"] is True and len(calls) == 1
    assert set(r) == {"task", "solved", "stop", "steps", "tool_calls", "malformed_calls", "tool_errors",
                      "nudges", "prompt_tokens", "completion_tokens", "messages"}


# verification gate -----------------------------------------------------------------------------------------
def test_gate_accepts_after_green_tests(task):
    llm = ScriptedLLM([reply(None, [("run_tests", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(run_tests=GREEN))
    assert r["stop"] == "final_answer" and r["nudges"] == 0


def test_gate_nudges_when_never_tested_then_gives_up(task):
    r = run_agent(task, ScriptedLLM([reply("done")]), FakeTools(), max_nudges=2)
    assert r["stop"] == "stopped_after_nudges" and r["nudges"] == 2 and r["steps"] == 3
    assert [m["content"] for m in r["messages"] if m["role"] == "user"][1:] == [NUDGE_UNVERIFIED] * 2


def test_gate_red_tests_four_stops(task):
    llm = ScriptedLLM([reply(None, [("run_tests", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(run_tests=RED))
    assert r["stop"] == "stopped_after_nudges" and r["nudges"] == 3


def test_gate_edit_after_green_is_nudged_and_retest_clears_it(task):
    llm = ScriptedLLM([reply(None, [("run_tests", {})]), reply(None, [("edit_file", {})]), reply("done"),
                       reply(None, [("run_tests", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(run_tests=GREEN, edit_file="OK: edited a.py"))
    assert r["stop"] == "final_answer" and r["nudges"] == 1


def test_gate_failed_edit_does_not_count(task):
    llm = ScriptedLLM([reply(None, [("run_tests", {})]), reply(None, [("edit_file", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(run_tests=GREEN, edit_file="ERROR: no such file"))
    assert r["stop"] == "final_answer" and r["nudges"] == 0


def test_gate_latest_run_tests_counts(task):
    llm = ScriptedLLM([reply(None, [("run_tests", {})]), reply(None, [("run_tests", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(run_tests=[GREEN, RED]), max_nudges=0)
    assert r["stop"] == "stopped_after_nudges"


def test_gate_zero_passed_is_not_green(task):
    llm = ScriptedLLM([reply(None, [("run_tests", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(run_tests="passed: 0, failed: 0, errors: 0"), max_nudges=0)
    assert r["stop"] == "stopped_after_nudges"


def test_gate_cut_off_nudge(task):
    r = run_agent(task, ScriptedLLM([reply("blah", finish_reason="length")]), FakeTools(), max_nudges=1)
    assert r["messages"][-2] == {"role": "user", "content": NUDGE_CUT_OFF}


def test_gate_off_with_verify_false(task):
    r = run_agent(task, ScriptedLLM([reply("done")]), FakeTools(), verify=False)
    assert r["stop"] == "final_answer" and r["nudges"] == 0


def test_gate_survives_compaction_and_budget_check_precedes_it(task, monkeypatch):
    seen = []
    # compaction drops the run_tests message entirely; the gate must still know the tests were green
    monkeypatch.setattr(agent, "compact_history",
                        lambda m, n: seen.append(n) or [m[0], m[1], {"role": "user", "content": "note"}])
    llm = ScriptedLLM([reply(None, [("run_tests", {})]), reply("done")])
    r = run_agent(task, llm, FakeTools(run_tests=GREEN), compact_at=1)
    assert r["stop"] == "final_answer" and seen == [1, 1]
