"""Deterministic syntax-check node for generated Python and vanilla JS.

This node is not an LLM agent. It parses Python with the standard
library and validates JavaScript with ``node --check`` when Node is
available. Failures write ``syntax_feedback`` so the dispatcher can
retry the coder with a tighter prompt.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from codegen_workflow.state import WorkflowState
from codegen_workflow.workspace import candidate_dir

# Relative path segments skipped while walking the candidate tree.
_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
    }
)

# File suffixes eligible for deterministic syntax review.
_PYTHON_SUFFIXES = frozenset({".py", ".pyw"})
_JAVASCRIPT_SUFFIXES = frozenset({".js", ".mjs", ".cjs"})

_JS_CHECK_TIMEOUT_SECONDS = 30


def _is_under_skipped_dir(relative: Path) -> bool:
    """Return whether a relative path sits under an ignored directory.

    Args:
        relative: Path relative to the candidate root.

    Returns:
        True when any path segment is in :data:`_SKIP_DIR_NAMES`.
    """
    return any(part in _SKIP_DIR_NAMES for part in relative.parts)


def _iter_checkable_files(candidate: Path) -> list[Path]:
    """Collect Python and vanilla JS files under the candidate tree.

    Args:
        candidate: Absolute candidate workspace directory.

    Returns:
        Sorted absolute paths eligible for syntax checking.
    """
    if not candidate.is_dir():
        return []
    found: list[Path] = []
    for path in candidate.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(candidate)
        except ValueError:
            continue
        if _is_under_skipped_dir(relative):
            continue
        suffix = path.suffix.lower()
        if suffix in _PYTHON_SUFFIXES or suffix in _JAVASCRIPT_SUFFIXES:
            found.append(path)
    return sorted(found)


def _check_python_syntax(path: Path, *, relative: str) -> str | None:
    """Compile a Python source file and return an error message if invalid.

    Args:
        path: Absolute path to the Python file.
        relative: Workspace-relative path used in feedback.

    Returns:
        Feedback string on failure, otherwise ``None``.
    """
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"{relative}: unable to read file ({exc})"
    except UnicodeDecodeError as exc:
        return f"{relative}: not valid UTF-8 ({exc})"

    try:
        compile(source, relative, "exec")
    except SyntaxError as exc:
        line = exc.lineno or "?"
        offset = exc.offset or "?"
        detail = exc.msg or "syntax error"
        return f"{relative}:{line}:{offset}: {detail}"
    return None


def _check_javascript_syntax(path: Path, *, relative: str, node_bin: str) -> str | None:
    """Validate a JavaScript file with ``node --check``.

    Args:
        path: Absolute path to the JavaScript file.
        relative: Workspace-relative path used in feedback.
        node_bin: Absolute or PATH-resolved ``node`` executable.

    Returns:
        Feedback string on failure, otherwise ``None``.
    """
    try:
        completed = subprocess.run(
            [node_bin, "--check", str(path)],
            capture_output=True,
            text=True,
            timeout=_JS_CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"{relative}: JavaScript syntax check timed out"
    except OSError as exc:
        return f"{relative}: unable to run node --check ({exc})"

    if completed.returncode == 0:
        return None
    detail = (completed.stderr or completed.stdout or "syntax error").strip()
    return f"{relative}: {detail}"


def syntax_check_node(state: WorkflowState) -> dict[str, Any]:
    """Run deterministic Python and vanilla JS syntax checks.

    Scans the candidate workspace for ``.py`` / ``.js`` (and common JS
    module suffixes). Python is validated via ``compile``. JavaScript is
    validated via ``node --check`` when Node.js is installed; when Node
    is missing, JS files are skipped without failing the stage.

    Args:
        state: Shared workflow state after a coder attempt.

    Returns:
        Partial state update with ``syntax_check_passed``,
        ``syntax_feedback``, and a routing ``status``. Does not select
        the next graph node.
    """
    workspace_path = state.get("workspace_path")
    if not workspace_path:
        feedback = ["workspace_path is required before syntax checking"]
        return {
            "syntax_check_passed": False,
            "syntax_feedback": feedback,
            "status": "syntax_check_failed",
            "errors": [{"type": "syntax_check_failed", "message": feedback[0]}],
        }

    candidate = candidate_dir(workspace_path)
    files = _iter_checkable_files(candidate)
    feedback: list[str] = []
    node_bin = shutil.which("node")
    skipped_js_without_node = False

    for path in files:
        relative = path.relative_to(candidate).as_posix()
        suffix = path.suffix.lower()
        if suffix in _PYTHON_SUFFIXES:
            error = _check_python_syntax(path, relative=relative)
            if error:
                feedback.append(error)
            continue

        if suffix in _JAVASCRIPT_SUFFIXES:
            if not node_bin:
                skipped_js_without_node = True
                continue
            error = _check_javascript_syntax(
                path,
                relative=relative,
                node_bin=node_bin,
            )
            if error:
                feedback.append(error)

    if skipped_js_without_node and not feedback:
        # Soft skip: vanilla JS is in scope, but Node is unavailable in
        # this environment so syntax cannot be verified deterministically.
        pass

    if feedback:
        return {
            "syntax_check_passed": False,
            "syntax_feedback": feedback,
            "status": "syntax_check_failed",
            "errors": [
                {
                    "type": "syntax_check_failed",
                    "message": "; ".join(feedback[:5]),
                }
            ],
        }

    return {
        "syntax_check_passed": True,
        "syntax_feedback": [],
        "status": "syntax_ok",
        "errors": [],
    }


__all__ = ["syntax_check_node"]
