"""One small test per docstring rule of the A2/A3 functions."""
import pytest
from mcp import types

from pa4.context import COMPACT_PREFIX, compact_history, truncate_output
from pa4.mcp_bridge import MCPToolBox
from pa4.mcp_server import build_mcp_server, call_result_to_text, mcp_tools_to_openai
from pa4.tasks import ToolError, fresh_copy
from pa4.tools import TOOL_SPECS, edit_file, edit_lines, search_code, view_file

from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def task(tmp_path):
    return fresh_copy(FIXTURES, "median", tmp_path / "median")


def test_view_clamps_and_formats(task):
    out = view_file(task, "src/stats.py", start=99, window=0).splitlines()
    assert out[0] == "src/stats.py (lines 8-8 of 8)" and len(out) == 2 and out[1].startswith("   8 | ")
    assert view_file(task, "src/stats.py", start=-5, window=1000).splitlines()[0] == "src/stats.py (lines 1-8 of 8)"


def test_view_empty_and_missing(task):
    (task / "empty.txt").write_text("")
    assert view_file(task, "empty.txt") == "empty.txt (empty file)"
    for bad in ("nope.py", "src"):
        with pytest.raises(ToolError, match=f"no such file: {bad}"):
            view_file(task, bad)


def test_search(task):
    out = search_code(task, "def ")
    assert out.splitlines()[0].startswith("src/stats.py:1: def median")
    assert "tests" not in out
    assert search_code(task, "s", max_hits=1).splitlines()[-1].startswith("[... ")
    assert search_code(task, "zzz") == "no matches for 'zzz'"
    with pytest.raises(ToolError):
        search_code(task, "")


def test_search_skips_binary(task):
    (task / "b.bin").write_bytes(b"\xff\xfe def")
    assert "b.bin" not in search_code(task, "def")


def test_edit_file_rules(task):
    p = task / "src/stats.py"
    before = p.read_text()
    for old, k in (("zzz", 0), ("", 0), ("s", None)):
        with pytest.raises(ToolError, match="old_str must match exactly once"):
            edit_file(task, "src/stats.py", old, "x")
    assert p.read_text() == before
    with pytest.raises(ToolError, match=r"^edit reverted: syntax error.*line 1"):
        edit_file(task, "src/stats.py", "def median(xs):", "def median(xs:")
    assert p.read_text() == before
    with pytest.raises(ToolError, match="no such file: new.py"):
        edit_file(task, "new.py", "a", "b")


def test_edit_lines_rules(task):
    p = task / "src/stats.py"
    n = len(p.read_text().splitlines())
    assert edit_lines(task, "src/stats.py", 1, 0, "# hi") == "OK: replaced lines 1-0 of src/stats.py (1 new lines)"
    assert p.read_text().startswith("# hi\ndef median")
    assert edit_lines(task, "src/stats.py", 1, 1, "").startswith("OK")
    assert len(p.read_text().splitlines()) == n
    before = p.read_text()
    for s, e in ((0, 0), (n + 2, n + 1), (2, 0), (1, n + 1)):
        with pytest.raises(ToolError):
            edit_lines(task, "src/stats.py", s, e, "x")
    with pytest.raises(ToolError, match="edit reverted: syntax error.*line"):
        edit_lines(task, "src/stats.py", 1, 1, "def (")
    assert p.read_text() == before


def test_specs_match_functions():
    names = [s["function"]["name"] for s in TOOL_SPECS]
    assert names == ["list_files", "view_file", "search_code", "edit_file", "edit_lines", "run_tests"]
    assert TOOL_SPECS[3]["function"]["parameters"]["required"] == ["path", "old_str", "new_str"]


def test_truncate():
    assert truncate_output("abc", 3) == "abc"
    assert truncate_output("a" * 7 + "b" * 7, 6) == "aaa\n[... 8 characters omitted ...]\nbbb"


def _call(i, name):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": str(i), "function": {"name": name, "arguments": "{}"}}]}


def _res(i, text):
    return {"role": "tool", "tool_call_id": str(i), "content": text}


def test_compact():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
            _call(1, "run_tests"), _res(1, "passed: 0\nmore"), _call(2, "view_file"), _res(2, "x" * 400),
            {"role": "assistant", "content": "done"}]
    assert compact_history(msgs, 10_000) == msgs and compact_history(msgs, 10_000) is not msgs
    out = compact_history(msgs, 60)
    assert out[:2] == msgs[:2] and out[-1] == msgs[-1] and out[2]["role"] == "user"
    assert out[3]["role"] != "tool"
    note = out[2]["content"]
    assert note.startswith(COMPACT_PREFIX) and "messages removed" in note and "run_tests x1" in note
    assert "last test result: passed: 0" in note and len(msgs) == 7
    # a tiny budget still keeps the last message and never starts the tail on a tool result
    assert compact_history(msgs[:6], 1)[-1] == msgs[5] or compact_history(msgs[:6], 1)[-2]["role"] != "tool"


def test_mcp_conversions():
    t = types.Tool(name="a", description=None, inputSchema={"type": "object", "properties": {}})
    spec = mcp_tools_to_openai([t])
    assert spec == [{"type": "function", "function": {"name": "a", "description": "", "parameters": t.inputSchema}}]
    assert spec[0]["function"]["parameters"] is not t.inputSchema
    txt = types.TextContent(type="text", text="hi")
    img = types.ImageContent(type="image", data="", mimeType="image/png")
    assert call_result_to_text(types.CallToolResult(content=[txt, img])) == "hi\n[image content omitted]"
    assert call_result_to_text(types.CallToolResult(content=[txt], isError=True)) == "ERROR: hi"


def test_mcp_server_matches_specs(task):
    with MCPToolBox(build_mcp_server(task)) as tb:
        by = {s["function"]["name"]: s["function"] for s in tb.specs}
        for s in TOOL_SPECS:
            f = s["function"]
            assert by[f["name"]]["description"] == f["description"]
            assert set(by[f["name"]]["parameters"]["properties"]) == set(f["parameters"]["properties"])
            assert by[f["name"]]["parameters"].get("required", []) == f["parameters"]["required"]
        assert tb.call("view_file", {"path": "src/stats.py", "window": 1}).startswith("src/stats.py (lines 1-1")
        assert tb.call("edit_file", {"path": "src/stats.py", "old_str": "zzz", "new_str": ""}).startswith("ERROR: ")
