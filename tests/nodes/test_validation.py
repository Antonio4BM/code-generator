"""Unit tests for the per-task validation node."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from codegen_workflow.nodes.validation import (
    collect_deterministic_validation_feedback,
    validation_node,
)
from codegen_workflow.schemas.validation import ValidationReport


def _workspace(tmp_path: Path) -> Path:
    """Create a minimal workspace with a candidate directory."""
    candidate = tmp_path / "candidate"
    candidate.mkdir(parents=True)
    return tmp_path


def _write(candidate: Path, relative: str, content: str) -> None:
    """Write a UTF-8 file under the candidate tree."""
    path = candidate / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _task(**overrides: Any) -> dict[str, Any]:
    """Build a minimal task payload."""
    payload = {
        "id": "T1",
        "title": "Implement greeting helper",
        "description": "Create helpers.py with a greet() function that returns hi.",
        "files": ["helpers.py"],
        "acceptance_criteria": [
            "helpers.py defines greet() returning the string hi.",
        ],
    }
    payload.update(overrides)
    return payload


def test_validation_requires_workspace_path() -> None:
    """Missing workspace_path fails validation explicitly."""
    update = validation_node({}, skip_llm=True)
    assert update["validation_passed"] is False
    assert update["status"] == "validation_failed"
    assert update["validation_feedback"]


def test_validation_passes_matching_created_files(tmp_path: Path) -> None:
    """Created files that exist and match the task files list pass."""
    workspace = _workspace(tmp_path)
    _write(workspace / "candidate", "helpers.py", "def greet() -> str:\n    return 'hi'\n")

    update = validation_node(
        {
            "workspace_path": str(workspace),
            "current_task": _task(),
            "coder_result": {
                "summary": "Added greet helper",
                "created_files": ["helpers.py"],
                "modified_files": [],
            },
        },
        skip_llm=True,
    )

    assert update["validation_passed"] is True
    assert update["validation_feedback"] == []
    assert update["status"] == "validation_ok"


def test_validation_fails_missing_expected_file(tmp_path: Path) -> None:
    """Missing task files produce actionable validation feedback."""
    workspace = _workspace(tmp_path)
    _write(workspace / "candidate", "other.py", "print('x')\n")

    update = validation_node(
        {
            "workspace_path": str(workspace),
            "current_task": _task(),
            "coder_result": {
                "summary": "Wrote wrong file",
                "created_files": ["other.py"],
                "modified_files": [],
            },
        },
        skip_llm=True,
    )

    assert update["validation_passed"] is False
    assert update["status"] == "validation_failed"
    assert any("helpers.py" in item for item in update["validation_feedback"])


def test_validation_fails_empty_file(tmp_path: Path) -> None:
    """Near-empty created files fail deterministic validation."""
    workspace = _workspace(tmp_path)
    _write(workspace / "candidate", "helpers.py", "\n")

    feedback = collect_deterministic_validation_feedback(
        workspace / "candidate",
        current_task=_task(),
        coder_result={
            "created_files": ["helpers.py"],
            "modified_files": [],
        },
    )
    assert any("empty" in item.lower() for item in feedback)


def test_validation_fails_stub_marker(tmp_path: Path) -> None:
    """Stub markers in created files fail deterministic validation."""
    workspace = _workspace(tmp_path)
    _write(
        workspace / "candidate",
        "helpers.py",
        "def greet() -> str:\n    raise NotImplementedError\n",
    )

    feedback = collect_deterministic_validation_feedback(
        workspace / "candidate",
        current_task=_task(),
        coder_result={
            "created_files": ["helpers.py"],
            "modified_files": [],
        },
    )
    assert any("NotImplementedError" in item for item in feedback)


def test_validation_fails_escape_corrupted_file(tmp_path: Path) -> None:
    """Literal \\n payloads without real newlines fail deterministic validation."""
    workspace = _workspace(tmp_path)
    (workspace / "candidate" / "index.html").write_text(
        '<!DOCTYPE html>\\n<html>\\n<body></body>\\n</html>',
        encoding="utf-8",
    )

    feedback = collect_deterministic_validation_feedback(
        workspace / "candidate",
        current_task=_task(
            files=["index.html"],
            description="Create landing page",
            acceptance_criteria=["Landing page renders users."],
        ),
        coder_result={"created_files": ["index.html"], "modified_files": []},
    )
    assert any("escape-corrupted" in item for item in feedback)


def test_validation_fails_when_coder_claims_missing_disk_file(tmp_path: Path) -> None:
    """Coder claims that do not exist on disk fail validation."""
    workspace = _workspace(tmp_path)

    update = validation_node(
        {
            "workspace_path": str(workspace),
            "current_task": _task(files=[]),
            "coder_result": {
                "summary": "Claimed a file",
                "created_files": ["missing.py"],
                "modified_files": [],
            },
        },
        skip_llm=True,
    )

    assert update["validation_passed"] is False
    assert any("missing.py" in item for item in update["validation_feedback"])


def test_validation_report_coerces_pass_fail_strings() -> None:
    """LLM spellings like 'pass'/'fail' are accepted as booleans."""
    from codegen_workflow.schemas.validation import ValidationReport

    report = ValidationReport.model_validate(
        {
            "passed": "pass",
            "feedback": [],
            "criteria_results": {"0": "pass", "1": "fail"},
            "reviewed_files": ["helpers.py"],
            "summary": "ok",
        }
    )
    assert report.passed is True
    assert report.criteria_results == {"0": True, "1": False}


def test_validation_uses_llm_report_on_failure(tmp_path: Path) -> None:
    """Semantic LLM failures populate validation_feedback."""
    workspace = _workspace(tmp_path)
    _write(workspace / "candidate", "helpers.py", "def greet() -> str:\n    return 'bye'\n")

    structured = MagicMock()
    structured.invoke.return_value = ValidationReport(
        passed=False,
        feedback=[
            "helpers.py greet() returns 'bye' but the task requires returning 'hi'."
        ],
        criteria_results={"criterion:0": False},
        reviewed_files=["helpers.py"],
        summary="Task incomplete",
    )
    model = MagicMock()
    model.with_structured_output.return_value = structured

    update = validation_node(
        {
            "workspace_path": str(workspace),
            "current_task": _task(),
            "coder_result": {
                "summary": "Added greet helper",
                "created_files": ["helpers.py"],
                "modified_files": [],
            },
        },
        model=model,
    )

    assert update["validation_passed"] is False
    assert update["status"] == "validation_failed"
    assert any("bye" in item for item in update["validation_feedback"])


def test_validation_allows_untouched_existing_task_files(tmp_path: Path) -> None:
    """Patch retries may leave some task files unchanged without failing."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(candidate, "index.html", "<!doctype html><html><body></body></html>\n")
    _write(candidate, "script.js", "async function load() { return []; }\n")
    _write(candidate, "styles.css", "body { margin: 0; }\n")

    feedback = collect_deterministic_validation_feedback(
        candidate,
        current_task=_task(
            id="T3",
            title="Create Frontend",
            description="Build the landing page.",
            files=["index.html", "script.js", "styles.css"],
            acceptance_criteria=["Landing page lists users."],
        ),
        coder_result={
            "summary": "Patched script.js only",
            "created_files": [],
            "modified_files": ["script.js"],
        },
    )
    assert feedback == []


def test_validation_llm_receives_all_expected_task_files(tmp_path: Path) -> None:
    """Semantic validation reviews expected task files, not only changed ones."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(candidate, "index.html", "<!doctype html><html><body>Users</body></html>\n")
    _write(candidate, "script.js", "async function loadUsers() { return []; }\n")

    structured = MagicMock()
    structured.invoke.return_value = ValidationReport(
        passed=True,
        feedback=[],
        criteria_results={"criterion:0": True},
        reviewed_files=["index.html", "script.js"],
        summary="Task complete",
    )
    model = MagicMock()
    model.with_structured_output.return_value = structured

    update = validation_node(
        {
            "workspace_path": str(workspace),
            "current_task": _task(
                id="T3",
                title="Create Frontend",
                description="Build the landing page.",
                files=["index.html", "script.js"],
                acceptance_criteria=["Landing page lists users."],
            ),
            "coder_result": {
                "summary": "Patched script.js",
                "created_files": [],
                "modified_files": ["script.js"],
            },
        },
        model=model,
    )

    assert update["validation_passed"] is True
    prompt = structured.invoke.call_args.args[0][1].content
    assert "### index.html" in prompt
    assert "### script.js" in prompt


def test_validation_uses_llm_report_on_success(tmp_path: Path) -> None:
    """Semantic LLM approval sets validation_passed."""
    workspace = _workspace(tmp_path)
    _write(workspace / "candidate", "helpers.py", "def greet() -> str:\n    return 'hi'\n")

    structured = MagicMock()
    structured.invoke.return_value = ValidationReport(
        passed=True,
        feedback=[],
        criteria_results={"criterion:0": True},
        reviewed_files=["helpers.py"],
        summary="Task complete",
    )
    model = MagicMock()
    model.with_structured_output.return_value = structured

    update = validation_node(
        {
            "workspace_path": str(workspace),
            "current_task": _task(),
            "coder_result": {
                "summary": "Added greet helper",
                "created_files": ["helpers.py"],
                "modified_files": [],
            },
        },
        model=model,
    )

    assert update["validation_passed"] is True
    assert update["status"] == "validation_ok"
    assert update["validation_feedback"] == []


def test_feedback_claim_contradicted_by_device_update_evidence() -> None:
    """Files with updateDevice + PUT /api/devices contradict a missing-update claim."""
    from codegen_workflow.nodes.validation import feedback_claim_contradicted_by_files

    contents = {
        "script.js": (
            "async function updateDevice() {\n"
            "  await fetch('/api/devices/' + id, { method: 'PUT', body: '{}' });\n"
            "}\n"
            "function editDevice(device) { updateDevice(); }\n"
        )
    }
    assert (
        feedback_claim_contradicted_by_files(
            "The implementation is missing the functionality to update an "
            "existing device, which is required by the task.",
            contents,
        )
        is True
    )


def test_validation_overrides_contradicted_llm_failure(tmp_path: Path) -> None:
    """False-negative LLM claims are ignored when files already show the behavior."""
    workspace = _workspace(tmp_path)
    _write(
        workspace / "candidate",
        "script.js",
        "async function updateDevice() {\n"
        "  await fetch('/api/devices/1', { method: 'PUT', body: '{}' });\n"
        "}\n"
        "function editDevice(d) { updateDevice(); }\n",
    )
    _write(
        workspace / "candidate",
        "index.html",
        "<button id='update-device'>Update Device</button>\n",
    )

    structured = MagicMock()
    structured.invoke.return_value = ValidationReport(
        passed=False,
        feedback=[
            "The implementation is missing the functionality to update an "
            "existing device, which is required by the task description "
            "and acceptance criteria."
        ],
        criteria_results={"criterion:0": False},
        reviewed_files=["script.js", "index.html"],
        summary="Task incomplete",
    )
    model = MagicMock()
    model.with_structured_output.return_value = structured

    update = validation_node(
        {
            "workspace_path": str(workspace),
            "current_task": _task(
                id="task_frontend_device_crud",
                title="Implement Device CRUD in Frontend",
                description="Device CRUD UI",
                files=["index.html", "script.js"],
                acceptance_criteria=[
                    "The frontend allows updating an existing device."
                ],
            ),
            "coder_result": {
                "summary": "Patched device update",
                "created_files": [],
                "modified_files": ["script.js", "index.html"],
            },
        },
        model=model,
    )

    assert update["validation_passed"] is True
    assert update["status"] == "validation_ok"
    assert update["validation_feedback"] == []


def test_validation_prompt_strips_check_feedback_block(tmp_path: Path) -> None:
    """Retry CHECK FEEDBACK text is not sent to the validation model."""
    from codegen_workflow.nodes.validation import _build_llm_prompt

    prompt = _build_llm_prompt(
        current_task=_task(
            description=(
                "Implement device CRUD.\n\n--- CHECK FEEDBACK ---\n"
                "Task validation failed. Fix these issues before continuing:\n"
                "- missing update device"
            )
        ),
        coder_result={"created_files": ["helpers.py"], "modified_files": []},
        file_contents={"helpers.py": "def greet():\n    return 'hi'\n"},
    )
    assert "Implement device CRUD." in prompt
    assert "CHECK FEEDBACK" not in prompt
    assert "missing update device" not in prompt


def test_collect_crud_requirement_feedback_flags_incomplete_ui() -> None:
    """Missing user/device CRUD operations produce deterministic feedback."""
    from codegen_workflow.nodes.validation import collect_crud_requirement_feedback

    feedback = collect_crud_requirement_feedback(
        current_task=_task(
            title="Create Frontend UI",
            description="Admin UI for users and devices",
            files=["script.js", "index.html"],
            acceptance_criteria=[
                "creating, updating, and deleting users",
                "creating, updating, and deleting devices",
            ],
        ),
        file_contents={
            "script.js": (
                "async function addUser() {\n"
                "  await fetch('/api/users', { method: 'POST', body: '{}' });\n"
                "}\n"
                "async function deleteUser(id) {\n"
                "  await fetch('/api/users/' + id, { method: 'DELETE' });\n"
                "}\n"
                "async function deleteDevice(id) {\n"
                "  await fetch('/api/devices/' + id, { method: 'DELETE' });\n"
                "}\n"
                "users.forEach(user => user.devices.forEach(d => {}));\n"
            )
        },
    )
    joined = " ".join(feedback).lower()
    assert "user update" in joined
    assert "device create" in joined
    assert "device update" in joined


def test_deterministic_validation_fails_incomplete_frontend_crud(tmp_path: Path) -> None:
    """Frontend tasks that omit required CRUD ops fail before the LLM judge."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(
        candidate,
        "script.js",
        "async function addUser() {\n"
        "  await fetch('/api/users', { method: 'POST', body: '{}' });\n"
        "}\n"
        "async function deleteUser(id) {\n"
        "  await fetch('/api/users/' + id, { method: 'DELETE' });\n"
        "}\n",
    )
    _write(candidate, "index.html", "<button onclick='addUser()'>Add</button>\n")

    feedback = collect_deterministic_validation_feedback(
        candidate,
        current_task=_task(
            id="T3",
            title="Create Frontend UI",
            description="Users and devices admin UI",
            files=["index.html", "script.js"],
            acceptance_criteria=[
                "creating, updating, and deleting users",
                "creating, updating, and deleting devices",
            ],
        ),
        coder_result={
            "summary": "Partial UI",
            "created_files": ["index.html", "script.js"],
            "modified_files": [],
        },
    )
    assert feedback
    assert any("device" in item.lower() for item in feedback)
