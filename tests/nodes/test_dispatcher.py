"""Unit tests for the deterministic dispatcher node."""

from __future__ import annotations

from typing import Any

from codegen_workflow.nodes.dispatcher import (
    DISPATCH_PHASE_DONE,
    DISPATCH_PHASE_INTEGRATING,
    DISPATCH_PHASE_RUNNING,
    dispatcher_node,
    topological_task_order,
)
from codegen_workflow.schemas.plan import ImplementationTask


def _task(
    task_id: str,
    *,
    dependencies: list[str] | None = None,
    files: list[str] | None = None,
) -> dict[str, Any]:
    """Build a minimal implementation-task payload."""
    return {
        "id": task_id,
        "story_id": "S1",
        "title": f"Task {task_id}",
        "description": f"Implement {task_id}",
        "task_type": "source",
        "dependencies": dependencies or [],
        "files": files or [f"{task_id}.py"],
        "acceptance_criteria": [f"{task_id} file exists and is non-empty."],
    }


def test_topological_task_order_respects_dependencies() -> None:
    """Dependent tasks run after their prerequisites."""
    tasks = [
        ImplementationTask.model_validate(_task("T3", dependencies=["T1", "T2"])),
        ImplementationTask.model_validate(_task("T1")),
        ImplementationTask.model_validate(_task("T2", dependencies=["T1"])),
    ]
    ordered = [task.id for task in topological_task_order(tasks)]
    assert ordered.index("T1") < ordered.index("T2")
    assert ordered.index("T2") < ordered.index("T3")


def test_dispatcher_starts_first_task() -> None:
    """Fresh dispatch assigns the first dependency-ready task."""
    update = dispatcher_node(
        {
            "plan": {
                "tasks": [
                    _task("T2", dependencies=["T1"]),
                    _task("T1"),
                ]
            },
            "status": "coding",
        }
    )
    assert update["dispatch_phase"] == DISPATCH_PHASE_RUNNING
    assert update["current_task"]["id"] == "T1"
    assert [task["id"] for task in update["pending_tasks"]] == ["T2"]
    assert update["completed_tasks"] == []
    assert update["status"] == "coding"


def test_dispatcher_advances_through_tasks() -> None:
    """After coder finishes a task, the next pending task is assigned."""
    update = dispatcher_node(
        {
            "plan": {"tasks": [_task("T1"), _task("T2")]},
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": _task("T1"),
            "pending_tasks": [_task("T2")],
            "completed_tasks": [],
            "task_results": [],
            "coder_result": {"summary": "did T1", "created_files": ["T1.py"]},
            "generated_files": ["T1.py"],
            "file_hashes": {"T1.py": "abc"},
            "iteration": 0,
            "status": "reviewing",
        }
    )
    assert update["current_task"]["id"] == "T2"
    assert update["pending_tasks"] == []
    assert update["completed_tasks"] == ["T1"]
    assert update["status"] == "coding"
    assert update["dispatch_phase"] == DISPATCH_PHASE_RUNNING


def test_dispatcher_completes_pass_and_increments_iteration() -> None:
    """When the queue is empty, dispatch enters integrating and bumps iteration."""
    update = dispatcher_node(
        {
            "plan": {"tasks": [_task("T1")]},
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": _task("T1"),
            "pending_tasks": [],
            "completed_tasks": [],
            "task_results": [],
            "coder_result": {
                "summary": "did T1",
                "created_files": ["T1.py"],
                "modified_files": [],
                "deleted_files": [],
                "unresolved_issues": [],
                "feedback_resolutions": {},
                "manifest_compliance": {"T1.py": True},
            },
            "generated_files": ["T1.py"],
            "file_hashes": {"T1.py": "abc"},
            "syntax_check_passed": True,
            "validation_passed": True,
            "iteration": 0,
            "status": "validation_ok",
        }
    )
    assert update["dispatch_phase"] == "integrating"
    assert update["status"] == "integrating"
    assert update["iteration"] == 1
    assert update["completed_tasks"] == ["T1"]
    assert update["current_task"]["id"] == "T1"
    assert "T1" in update["coder_result"]["summary"]


def test_dispatcher_finalizes_after_integration_pass() -> None:
    """Successful integration finalizes the dispatch pass for review."""
    update = dispatcher_node(
        {
            "plan": {"tasks": [_task("T1")]},
            "dispatch_phase": DISPATCH_PHASE_INTEGRATING,
            "current_task": _task("T1"),
            "pending_tasks": [],
            "completed_tasks": ["T1"],
            "task_results": [{"task_id": "T1", "coder_result": {"summary": "ok"}}],
            "coder_result": {"summary": "[T1] ok"},
            "generated_files": ["T1.py"],
            "file_hashes": {"T1.py": "abc"},
            "integration_check_passed": True,
            "status": "reviewing",
        }
    )
    assert update["dispatch_phase"] == DISPATCH_PHASE_DONE
    assert update["status"] == "reviewing"
    assert update["current_task"] == {}
    assert update["integration_check_passed"] is True


def test_dispatcher_full_plan_fallback_without_tasks() -> None:
    """Plans without tasks still get one full-plan coder invocation."""
    update = dispatcher_node(
        {
            "plan": {"project_name": "demo", "tasks": []},
            "status": "coding",
        }
    )
    assert update["dispatch_phase"] == DISPATCH_PHASE_RUNNING
    assert update["current_task"] == {}
    assert update["pending_tasks"] == []
    assert update["status"] == "coding"


def test_dispatcher_propagates_coder_failure() -> None:
    """Coder failures stop the dispatch pass."""
    update = dispatcher_node(
        {
            "plan": {"tasks": [_task("T1")]},
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": _task("T1"),
            "pending_tasks": [_task("T2")],
            "status": "coder_failed",
            "errors": [{"type": "coder_error", "message": "boom"}],
        }
    )
    assert update["dispatch_phase"] == "failed"
    assert update["status"] == "coder_failed"


def test_dispatcher_retries_same_task_after_syntax_failure() -> None:
    """Syntax-check failures keep the current task and enrich its prompt."""
    update = dispatcher_node(
        {
            "plan": {"tasks": [_task("T1"), _task("T2")]},
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": _task("T1"),
            "pending_tasks": [_task("T2")],
            "completed_tasks": [],
            "task_results": [],
            "syntax_check_passed": False,
            "syntax_feedback": ["T1.py:1:1: invalid syntax"],
            "status": "syntax_check_failed",
            "iteration": 0,
            "check_retry_count": 0,
        }
    )
    assert update["dispatch_phase"] == DISPATCH_PHASE_RUNNING
    assert update["current_task"]["id"] == "T1"
    assert update["pending_tasks"][0]["id"] == "T2"
    assert update["completed_tasks"] == []
    assert update["status"] == "coding"
    assert "iteration" not in update
    assert update["check_retry_count"] == 1
    assert "invalid syntax" in update["current_task"]["description"]
    assert "--- CHECK FEEDBACK ---" in update["current_task"]["description"]
    assert update["current_task"]["acceptance_criteria"] == [
        "T1 file exists and is non-empty."
    ]


def test_dispatcher_retries_same_task_after_validation_failure() -> None:
    """Validation failures keep the current task and enrich its prompt."""
    update = dispatcher_node(
        {
            "plan": {"tasks": [_task("T1"), _task("T2")]},
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": _task("T1"),
            "pending_tasks": [_task("T2")],
            "completed_tasks": [],
            "task_results": [],
            "validation_passed": False,
            "validation_feedback": [
                "T1.py is missing the required greet() function from the task."
            ],
            "status": "validation_failed",
            "iteration": 0,
            "check_retry_count": 2,
        }
    )
    assert update["dispatch_phase"] == DISPATCH_PHASE_RUNNING
    assert update["current_task"]["id"] == "T1"
    assert update["pending_tasks"][0]["id"] == "T2"
    assert update["completed_tasks"] == []
    assert update["status"] == "coding"
    assert "iteration" not in update
    assert update["check_retry_count"] == 3
    assert "Task validation failed" in update["current_task"]["description"]
    assert "greet()" in update["current_task"]["description"]
    assert "--- CHECK FEEDBACK ---" in update["current_task"]["description"]
    assert update["current_task"]["acceptance_criteria"] == [
        "T1 file exists and is non-empty."
    ]


def test_dispatcher_replaces_prior_check_feedback_block() -> None:
    """Repeated check failures replace the CHECK FEEDBACK block instead of stacking."""
    original = "Implement T1."
    update = dispatcher_node(
        {
            "plan": {"tasks": [_task("T1")]},
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": {
                **_task("T1"),
                "description": (
                    f"{original}\n\n--- CHECK FEEDBACK ---\n"
                    "Task validation failed. Fix these issues before continuing:\n"
                    "- old feedback"
                ),
            },
            "pending_tasks": [],
            "completed_tasks": [],
            "task_results": [],
            "validation_passed": False,
            "validation_feedback": ["new feedback"],
            "status": "validation_failed",
            "iteration": 0,
            "check_retry_count": 1,
        }
    )
    description = update["current_task"]["description"]
    assert description.count("--- CHECK FEEDBACK ---") == 1
    assert "old feedback" not in description
    assert "new feedback" in description
    assert description.startswith(original)


def test_dispatcher_exhausts_check_retries() -> None:
    """Too many check failures terminate the dispatch pass."""
    from codegen_workflow.routing import MAX_CHECK_RETRIES, STATUS_CHECK_RETRIES_EXHAUSTED

    update = dispatcher_node(
        {
            "plan": {"tasks": [_task("T1")]},
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": _task("T1"),
            "pending_tasks": [],
            "completed_tasks": [],
            "task_results": [],
            "validation_passed": False,
            "validation_feedback": ["still incomplete"],
            "status": "validation_failed",
            "iteration": 0,
            "check_retry_count": MAX_CHECK_RETRIES,
        }
    )
    assert update["dispatch_phase"] == "failed"
    assert update["status"] == STATUS_CHECK_RETRIES_EXHAUSTED
    assert update["check_retry_count"] == MAX_CHECK_RETRIES
    assert update.get("iteration", 0) == 0