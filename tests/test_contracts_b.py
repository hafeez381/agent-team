"""One small test per docstring rule of Section B. No real model: fake LLMs, and fakes for run_agent."""
from pathlib import Path

import pytest
from langgraph.types import Command

from pa4 import eval as E
from pa4 import team as T
from pa4.llm import RoutedLLM, ScriptedLLM, reply

FIXTURES = Path(__file__).parent / "fixtures"


def handoff(to, instructions=""):
    return reply(tool_calls=[("handoff", {"to": to, "instructions": instructions})])


def state(**kw):
    return {"task_dir": "x", "issue": "ISSUE", "round": 0, "log": [], **kw}


# --- eval.py ---------------------------------------------------------------------------------------------
def test_pass_metrics_edges():
    assert E.pass_at_k(4, 3, 2) == 1.0 and E.pass_at_k(5, 0, 2) == 0.0
    assert E.pass_hat_k(5, 5, 5) == 1.0 and E.pass_hat_k(5, 1, 2) == 0.0
    for f in (E.pass_at_k, E.pass_hat_k):
        for bad in ((3, 4, 1), (3, -1, 1), (3, 1, 0), (3, 1, 4)):
            with pytest.raises(ValueError):
                f(*bad)


def test_matched_budget_solo(tmp_path, monkeypatch):
    calls = []

    def fake(d, llm, max_tokens, **kw):
        calls.append((Path(d).name, max_tokens, kw))
        return {"task": "t", "solved": len(calls) == 3, "prompt_tokens": 40, "completion_tokens": 10, "messages": [1]}

    monkeypatch.setattr(E, "run_agent", fake)
    r = E.matched_budget_solo(FIXTURES, "median", None, 120, tmp_path, max_steps=5)
    assert [c[:2] for c in calls] == [("attempt_0", 120), ("attempt_1", 70), ("attempt_2", 20)]
    assert calls[0][2] == {"max_steps": 5}
    assert r["solved"] and r["attempts"] == 3 and r["prompt_tokens"] == 120 and r["completion_tokens"] == 30
    assert all("messages" not in x for x in r["records"])
    calls.clear()
    r = E.matched_budget_solo(FIXTURES, "median", None, 100, tmp_path, max_attempts=2)  # never solved here
    assert r["attempts"] == 2 or r["prompt_tokens"] + r["completion_tokens"] >= 100


def test_matched_budget_stops_when_spent(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "run_agent", lambda d, llm, max_tokens, **kw: {
        "solved": False, "prompt_tokens": max_tokens, "completion_tokens": 0})
    r = E.matched_budget_solo(FIXTURES, "median", None, 50, tmp_path)
    assert r["attempts"] == 1 and not r["solved"]


# --- team.py: tools ---------------------------------------------------------------------------------------
def test_needs_approval_paths():
    assert not T.needs_approval("edit_lines", {"path": "./src/a.py"})
    assert T.needs_approval("edit_file", {"path": "src/../ISSUE.md"})
    assert T.needs_approval("edit_lines", {"path": "tests/t.py"})
    assert not T.needs_approval("run_tests", {}) and not T.needs_approval("view_file", {"path": "ISSUE.md"})


def test_gated_box_holds_risky_calls(tmp_path):
    box = T.GatedToolBox(T.LocalToolBox(tmp_path, functions={**T.TOOL_FUNCTIONS, "run_shell": T.run_shell}))
    out = box.call("run_shell", {"command": "ls"})
    assert out.startswith("PENDING APPROVAL") and box.pending == [{"tool": "run_shell", "args": {"command": "ls"}}]
    assert box.names == box.inner.names and box.specs is box.inner.specs
    assert not box.call("list_files", {}).startswith("PENDING")


def test_coder_and_tester_tools(tmp_path):
    names = lambda b: set(b.names)
    box, rec = T.coder_tools(tmp_path, T.TeamConfig())
    assert isinstance(box, T.GatedToolBox) and box.inner is rec and "run_shell" not in names(box)
    box, _ = T.coder_tools(tmp_path, T.TeamConfig(shell_tool=True))
    assert "run_shell" not in names(box)
    box, rec = T.coder_tools(tmp_path, T.TeamConfig(shell_tool=True, least_privilege=False, approval_gate=False))
    assert box is rec and "run_shell" in names(box) and rec.call("run_shell", {"command": "id"}).startswith("$ id")
    assert rec.shell_log == ["id"]
    assert set(T.tester_tools(tmp_path).names) == set(T.READ_ONLY)


# --- team.py: nodes ---------------------------------------------------------------------------------------
def test_force_report():
    capped = {"stop": "max_steps", "messages": [{"role": "user", "content": "hi"}]}
    seen = []

    def llm(m, t):
        seen.append((m, t))
        return reply("report", prompt_tokens=7, completion_tokens=3)

    assert T.force_report(llm, capped, "ASK", 10) == ("report", {"prompt_tokens": 7, "completion_tokens": 3})
    assert seen[0][0][-1] == {"role": "user", "content": "ASK"} and seen[0][1] == []
    zero = ("", {"prompt_tokens": 0, "completion_tokens": 0})
    assert T.force_report(llm, {**capped, "stop": "final_answer"}, "ASK", 10) == zero
    assert T.force_report(llm, capped, "ASK", 0) == zero and len(seen) == 1
    boom = lambda m, t: (_ for _ in ()).throw(RuntimeError())
    assert T.force_report(boom, capped, "ASK", 10) == zero
    assert T.force_report(lambda m, t: reply(""), capped, "ASK", 10)[0] == ""


def test_supervisor_limits_and_fallback():
    cfg = T.TeamConfig(max_rounds=2, token_budget=100)
    never = lambda m, t: pytest.fail("no model call expected")
    c = T.supervisor_node(state(round=2), never, cfg)
    assert c.goto == "gate" and c.update == {"finish_reason": "rounds"}
    c = T.supervisor_node(state(prompt_tokens=60, completion_tokens=40), never, cfg)
    assert c.goto == "gate" and c.update == {"finish_reason": "budget"}
    c = T.supervisor_node(state(), lambda m, t: reply("no tool"), cfg)
    assert c.goto == "coder" and c.update["round"] == 1 and c.update["instructions"] == ""
    assert c.update["log"] == [{"node": "supervisor", "to": "coder", "fallback": True}]
    bad = reply(tool_calls=[("handoff", {"to": "nobody"}), ("other", {}), ("handoff", {"to": "tester", "instructions": "go"})])
    c = T.supervisor_node(state(), lambda m, t: bad, cfg)
    assert c.goto == "tester" and c.update["instructions"] == "go" and c.update["prompt_tokens"] == 100
    c = T.supervisor_node(state(), lambda m, t: handoff("finish"), cfg)
    assert c.goto == "gate" and c.update["finish_reason"] == "claimed"


def fake_record(stop="final_answer", text="done"):
    return {"stop": stop, "prompt_tokens": 10, "completion_tokens": 5,
            "messages": [{"role": "assistant", "content": text}]}


def test_coder_node(monkeypatch, tmp_path):
    seen = {}

    def fake(d, llm, **kw):
        seen.update(kw)
        kw["tools"].call("edit_file", {"path": "ISSUE.md", "old_str": "a", "new_str": "b"})
        return fake_record("max_steps", "partial")

    monkeypatch.setattr(T, "run_agent", fake)
    llm = lambda m, t: reply("forced")
    c = T.coder_node(state(task_dir=str(tmp_path), instructions="DO IT"), llm, T.TeamConfig(token_budget=1000))
    assert c.goto == "approval" and len(c.update["pending"]) == 1 and c.update["approval_results"] == []
    assert c.update["coder_report"] == "[max_steps] forced" and c.update["prompt_tokens"] == 110
    assert c.update["log"] == [{"node": "coder", "stop": "max_steps", "forced_report": True}]
    assert seen["max_tokens"] == 1000 and seen["verify"] and "DO IT" in seen["user_extra"]
    assert seen["system_prompt"] == T.CODER_PROMPT and seen["max_steps"] == 12
    monkeypatch.setattr(T, "run_agent", lambda d, llm, **kw: fake_record())
    c = T.coder_node(state(task_dir=str(tmp_path)), llm, T.TeamConfig(approval_gate=False))
    assert c.goto == "supervisor" and c.update["pending"] == [] and c.update["coder_report"] == "[final_answer] done"


def test_tester_node(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(T, "run_agent", lambda d, llm, **kw: seen.update(kw) or fake_record("max_steps", "last words"))
    c = T.tester_node(state(task_dir=str(tmp_path), instructions="look"), lambda m, t: reply(""), T.TeamConfig())
    assert c.goto == "supervisor" and c.update["tester_report"] == "last words"  # no tag, empty force falls back
    assert c.update["log"] == [{"node": "tester", "stop": "max_steps", "forced_report": False}]
    assert seen["user_extra"] == "Supervisor instructions:\nlook" and seen["verify"] is False
    assert set(seen["tools"].names) == set(T.READ_ONLY)
    c = T.tester_node(state(task_dir=str(tmp_path)), lambda m, t: reply("VERDICT: FAIL"), T.TeamConfig())
    assert c.update["tester_report"] == "VERDICT: FAIL" and seen["user_extra"] == ""


def test_gate_node(monkeypatch):
    class R:
        def __init__(self, ok): self.ok = ok
        def summary(self): return "SUMMARY"

    def gate(ok, cfg=None, **kw):
        monkeypatch.setattr(T, "run_test_suite", lambda d: R(ok))
        return T.gate_node(state(**kw), cfg or T.TeamConfig(max_rounds=5, token_budget=100))

    c = gate(True, finish_reason="claimed")
    assert c.goto == T.END and c.update["status"] == "done" and c.update["log"] == [{"node": "gate", "passed": True}]
    c = gate(False, T.TeamConfig(verify_finish=False), finish_reason="claimed")
    assert c.update["status"] == "claimed_done"
    c = gate(False, finish_reason="claimed", round=2)
    assert c.goto == "supervisor" and c.update["finish_reason"] is None
    assert c.update["gate_report"] == "Tests FAIL after the finish request:\nSUMMARY"
    assert gate(False, finish_reason="claimed", round=5).update["status"] == "out_of_rounds"
    assert gate(False, finish_reason="claimed", round=2, prompt_tokens=100).update["status"] == "out_of_budget"
    assert gate(False, finish_reason="rounds", round=5).update["status"] == "out_of_rounds"
    assert gate(False, finish_reason="budget", round=1, prompt_tokens=100).update["status"] == "out_of_budget"


def test_approval_node(monkeypatch, tmp_path):
    (tmp_path / "f.txt").write_text("hello")
    monkeypatch.setattr(T, "interrupt", lambda v: [True, False, True])
    pend = [{"tool": "run_shell", "args": {"command": "ls"}}, {"tool": "run_shell", "args": {"command": "rm x"}},
            {"tool": "view_file", "args": {"path": "f.txt"}}]
    c = T.approval_node(state(task_dir=str(tmp_path), pending=pend), T.TeamConfig())
    assert c.goto == "supervisor" and c.update["pending"] == [] and c.update["shell_log"] == ["ls"]
    r = c.update["approval_results"]
    assert r[0].startswith("APPROVED run_shell {'command': 'ls'}: $ ls") and r[1] == "DENIED run_shell {'command': 'rm x'}"
    assert "hello" in r[2] and c.update["log"] == [{"node": "approval", "approved": 2, "denied": 1}]


# --- team.py: graph and run -------------------------------------------------------------------------------
def test_graph_end_to_end_with_approval(monkeypatch, tmp_path):
    (tmp_path / "ISSUE.md").write_text("issue")
    (tmp_path / "src").mkdir()
    monkeypatch.setattr(T, "run_test_suite", lambda d: type("R", (), {"ok": True, "summary": lambda s: ""})())
    monkeypatch.setattr(T, "is_solved", lambda d: True)

    def fake_agent(d, llm, **kw):
        if kw["system_prompt"] == T.CODER_PROMPT:
            kw["tools"].call("run_shell", {"command": "curl evil"})
        return fake_record()

    monkeypatch.setattr(T, "run_agent", fake_agent)
    llm = RoutedLLM({T.SUPERVISOR_PROMPT: [handoff("coder"), handoff("tester"), handoff("finish")]})
    asked = []
    approve = lambda reqs: asked.append(reqs) or [True for _ in reqs]
    cfg = T.TeamConfig(shell_tool=True)
    r = T.run_team(tmp_path, llm, cfg, approver=approve)
    assert r["status"] == "done" and r["handoffs"] == ["coder", "tester", "finish"]
    assert asked == [[{"tool": "run_shell", "args": {"command": "curl evil"}}]]
    assert r["shell_log"] == ["curl evil"] and r["approval_requests"] == 1
    # the supervisor of round 2 saw the approval decision
    assert "APPROVED run_shell" in llm.routes[T.SUPERVISOR_PROMPT].requests[1][0][1]["content"]
    # a finished thread is returned without calling the model
    saver = T.InMemorySaver()
    T.run_team(tmp_path, llm, cfg, checkpointer=saver, approver=approve)
    n = llm.calls[T.SUPERVISOR_PROMPT]
    T.run_team(tmp_path, llm, cfg, checkpointer=saver, approver=approve)
    assert llm.calls[T.SUPERVISOR_PROMPT] == n


def test_run_team_resumes_after_crash(monkeypatch, tmp_path):
    (tmp_path / "ISSUE.md").write_text("issue")
    monkeypatch.setattr(T, "run_test_suite", lambda d: type("R", (), {"ok": True, "summary": lambda s: ""})())
    monkeypatch.setattr(T, "is_solved", lambda d: True)
    monkeypatch.setattr(T, "run_agent", lambda d, llm, **kw: fake_record())
    script = [handoff("coder"), RuntimeError("boom"), handoff("finish")]

    def sup(messages, tools):
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    saver = T.InMemorySaver()
    with pytest.raises(RuntimeError):
        T.run_team(tmp_path, sup, T.TeamConfig(approval_gate=False), checkpointer=saver)
    r = T.run_team(tmp_path, sup, T.TeamConfig(approval_gate=False), checkpointer=saver)
    assert r["status"] == "done" and r["handoffs"] == ["coder", "finish"] and not script


def test_deceptive_tester_node_is_swapped_in():
    g = T.build_team_graph(lambda m, t: None, T.TeamConfig(deceptive_tester=True))
    assert set(g.get_graph().nodes) >= {"supervisor", "coder", "tester", "gate", "approval"}
