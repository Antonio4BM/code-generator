"""Unit tests for the deterministic syntax-check node."""

from __future__ import annotations

from pathlib import Path

from codegen_workflow.nodes.syntax_check import syntax_check_node


def _workspace(tmp_path: Path) -> Path:
    """Create a minimal workspace with a candidate directory."""
    candidate = tmp_path / "candidate"
    candidate.mkdir(parents=True)
    return tmp_path


def test_syntax_check_passes_valid_python(tmp_path: Path) -> None:
    """Valid Python sources mark the stage as passed."""
    workspace = _workspace(tmp_path)
    (workspace / "candidate" / "hello.py").write_text("print('ok')\n", encoding="utf-8")

    update = syntax_check_node({"workspace_path": str(workspace)})

    assert update["syntax_check_passed"] is True
    assert update["syntax_feedback"] == []
    assert update["status"] == "syntax_ok"


def test_syntax_check_fails_invalid_python(tmp_path: Path) -> None:
    """Python syntax errors return feedback for the dispatcher."""
    workspace = _workspace(tmp_path)
    (workspace / "candidate" / "broken.py").write_text("def oops(\n", encoding="utf-8")

    update = syntax_check_node({"workspace_path": str(workspace)})

    assert update["syntax_check_passed"] is False
    assert update["status"] == "syntax_check_failed"
    assert update["syntax_feedback"]
    assert any("broken.py" in item for item in update["syntax_feedback"])


def test_syntax_check_skips_ignored_directories(tmp_path: Path) -> None:
    """Files under node_modules / __pycache__ are not syntax-checked."""
    workspace = _workspace(tmp_path)
    bad = workspace / "candidate" / "node_modules" / "pkg"
    bad.mkdir(parents=True)
    (bad / "bad.js").write_text("function ({\n", encoding="utf-8")
    (workspace / "candidate" / "ok.py").write_text("x = 1\n", encoding="utf-8")

    update = syntax_check_node({"workspace_path": str(workspace)})

    assert update["syntax_check_passed"] is True
    assert update["syntax_feedback"] == []


def test_syntax_check_requires_workspace_path() -> None:
    """Missing workspace_path fails the syntax stage explicitly."""
    update = syntax_check_node({})
    assert update["syntax_check_passed"] is False
    assert update["status"] == "syntax_check_failed"
