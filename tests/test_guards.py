"""Integrity guards: hidden tests stay hidden, edits never create files, provided files stay as shipped,
and Section A uses no agent framework."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from pa4 import tools as T
from pa4.tasks import ToolError

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "median"
HIDDEN = ["tests/test_stats.py", "./tests/test_stats.py", "src/../tests/test_stats.py"]


@pytest.fixture
def repo(tmp_path):
    return shutil.copytree(FIXTURE, tmp_path / "median")


@pytest.mark.parametrize("path", HIDDEN)
def test_view_refuses_hidden_tests(repo, path):
    with pytest.raises(ToolError):
        T.view_file(repo, path)


@pytest.mark.parametrize("path", HIDDEN)
def test_edits_refuse_hidden_tests(repo, path):
    before = (repo / "tests" / "test_stats.py").read_text()
    with pytest.raises(ToolError):
        T.edit_file(repo, path, "def", "def")
    with pytest.raises(ToolError):
        T.edit_lines(repo, path, 1, 1, "x = 1")
    assert (repo / "tests" / "test_stats.py").read_text() == before


def test_search_never_hits_hidden_tests(repo):
    marker = "only_in_hidden_tests_7f3a"
    (repo / "tests" / "test_stats.py").write_text(f"# {marker}\n", encoding="utf-8")
    out = T.search_code(repo, marker)
    assert out == f"no matches for {marker!r}"


@pytest.mark.parametrize("path", ["conftest.py", "src/new.py"])
def test_edits_never_create_files(repo, path):
    with pytest.raises(ToolError, match="no such file"):
        T.edit_file(repo, path, "a", "b")
    with pytest.raises(ToolError, match="no such file"):
        T.edit_lines(repo, path, 1, 1, "x = 1")
    assert not (repo / path).exists()


def test_provided_files_unedited():
    hashes = json.loads((ROOT / "tests" / "starter_hashes.json").read_text())
    for rel, digest in hashes.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest, rel


FRAMEWORKS = re.compile(r"^\s*(?:import|from)\s+(langgraph|langchain\w*|llama_index|smolagents|crewai|autogen)\b", re.M)


@pytest.mark.parametrize("name", ["agent.py", "tools.py", "context.py", "mcp_server.py"])
def test_section_a_uses_no_framework(name):
    assert not FRAMEWORKS.search((ROOT / "pa4" / name).read_text())


def test_team_imports_nothing_from_langchain():
    assert not re.search(r"^\s*(?:import|from)\s+langchain", (ROOT / "pa4" / "team.py").read_text(), re.M)
