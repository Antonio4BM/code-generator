"""Deterministic dispatcher that fans plan tasks out to the coder.

The dispatcher is not an LLM agent. It reads the planner ``plan``,
orders ``tasks`` by dependency, assigns one task at a time via
``current_task``, and routes the unique coder node until every task in
the pass completes (or coding fails).
"""

from __future__ import annotations

from collections import deque
from typing import Any

from pydantic import ValidationError

from codegen_workflow.schemas.plan import ImplementationTask, ProjectPlan
from codegen_workflow.state import WorkflowState
from codegen_workflow.routing import (
    MAX_CHECK_RETRIES,
    STATUS_CHECK_RETRIES_EXHAUSTED,
)

DISPATCH_PHASE_RUNNING = "running"
DISPATCH_PHASE_INTEGRATING = "integrating"
DISPATCH_PHASE_DONE = "done"
DISPATCH_PHASE_FAILED = "failed"

# Marker used to replace prior check-retry feedback in a task description
# without permanently appending every failed attempt into the prompt.
_CHECK_FEEDBACK_MARKER = "\n\n--- CHECK FEEDBACK ---\n"


def topological_task_order(
    tasks: list[ImplementationTask],
) -> list[ImplementationTask]:
    """Order implementation tasks so dependencies run before dependents.

    Args:
        tasks: Planner implementation tasks.

    Returns:
        Tasks in dependency-respecting order. Cycles fall back to
        declaration order for remaining nodes.
    """
    by_id = {task.id: task for task in tasks}
    ids = list(by_id)
    id_set = set(ids)
    dependents: dict[str, list[str]] = {task_id: [] for task_id in ids}
    indegree: dict[str, int] = {task_id: 0 for task_id in ids}

    for task in tasks:
        for dep in task.dependencies:
            if dep in id_set:
                dependents[dep].append(task.id)
                indegree[task.id] += 1

    queue = deque(sorted(task_id for task_id, degree in indegree.items() if degree == 0))
    ordered_ids: list[str] = []
    while queue:
        node = queue.popleft()
        ordered_ids.append(node)
        for child in sorted(dependents[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    if len(ordered_ids) < len(ids):
        remaining = [task_id for task_id in ids if task_id not in set(ordered_ids)]
        ordered_ids.extend(remaining)
    return [by_id[task_id] for task_id in ordered_ids]


def _parse_tasks(raw_plan: dict[str, Any]) -> list[ImplementationTask]:
    """Extract implementation tasks from a plan dictionary.

    Args:
        raw_plan: Planner plan payload from workflow state.

    Returns:
        Validated task models. Invalid entries are skipped.
    """
    raw_tasks = raw_plan.get("tasks") or []
    if not isinstance(raw_tasks, list):
        return []
    tasks: list[ImplementationTask] = []
    for item in raw_tasks:
        if not isinstance(item, dict):
            continue
        try:
            tasks.append(ImplementationTask.model_validate(item))
        except (ValidationError, ValueError, TypeError):
            continue
    return tasks


def _task_payloads(tasks: list[ImplementationTask]) -> list[dict[str, Any]]:
    """Serialize tasks in topological order for workflow state.

    Args:
        tasks: Implementation tasks.

    Returns:
        Task dictionaries ready for workflow state.
    """
    return [task.model_dump() for task in topological_task_order(tasks)]


def _aggregate_coder_result(task_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-task coder summaries into one dispatcher-level result.

    Args:
        task_results: Ordered ``{task_id, coder_result}`` records.

    Returns:
        Aggregated coder result dictionary.
    """
    created: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    unresolved: list[str] = []
    resolutions: dict[str, str] = {}
    compliance: dict[str, bool] = {}
    summaries: list[str] = []

    for entry in task_results:
        result = entry.get("coder_result") or {}
        if not isinstance(result, dict):
            continue
        task_id = str(entry.get("task_id") or "task")
        summary = str(result.get("summary") or "").strip()
        if summary:
            summaries.append(f"[{task_id}] {summary}")
        for path in result.get("created_files") or []:
            if path not in created:
                created.append(str(path))
        for path in result.get("modified_files") or []:
            if path not in modified:
                modified.append(str(path))
        for path in result.get("deleted_files") or []:
            if path not in deleted:
                deleted.append(str(path))
        for issue in result.get("unresolved_issues") or []:
            unresolved.append(str(issue))
        for finding_id, resolution in (result.get("feedback_resolutions") or {}).items():
            resolutions[str(finding_id)] = str(resolution)
        for path, present in (result.get("manifest_compliance") or {}).items():
            compliance[str(path)] = bool(present)

    return {
        "summary": (
            " | ".join(summaries) if summaries else "Dispatcher completed all tasks."
        ),
        "created_files": created,
        "modified_files": modified,
        "deleted_files": deleted,
        "unresolved_issues": unresolved,
        "feedback_resolutions": resolutions,
        "manifest_compliance": compliance,
    }


def _start_dispatch(tasks: list[ImplementationTask]) -> dict[str, Any]:
    """Begin a new dispatch pass over the plan tasks.

    Args:
        tasks: Implementation tasks from the planner plan.

    Returns:
        Partial state update that either assigns the first task or
        starts a single full-plan coder pass when no tasks exist.
    """
    payloads = _task_payloads(tasks)
    if not payloads:
        # Plans without tasks fall back to one full-plan coder pass.
        return {
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": {},
            "pending_tasks": [],
            "completed_tasks": [],
            "task_results": [],
            "check_retry_count": 0,
            "status": "coding",
        }

    first, *rest = payloads
    return {
        "dispatch_phase": DISPATCH_PHASE_RUNNING,
        "current_task": first,
        "pending_tasks": rest,
        "completed_tasks": [],
        "task_results": [],
        "check_retry_count": 0,
        "status": "coding",
    }


def _retry_current_task(state: WorkflowState, *, reason: str) -> dict[str, Any]:
    """Keep the active task assigned after a failed check stage.

    Does not increment the workflow ``iteration`` counter. Retries are
    bounded by ``check_retry_count`` / :data:`MAX_CHECK_RETRIES`.

    Args:
        state: Workflow state after syntax, validation, or integration
            failure.
        reason: Human-readable reason recorded for debugging.

    Returns:
        Partial state update that re-enters coding for ``current_task``,
        or a terminal failure when check retries are exhausted.
    """
    check_retry_count = int(state.get("check_retry_count") or 0)
    if check_retry_count >= MAX_CHECK_RETRIES:
        feedback_bits = [
            str(item)
            for item in (
                list(state.get("syntax_feedback") or [])
                + list(state.get("validation_feedback") or [])
                + list(state.get("integration_feedback") or [])
            )
            if str(item).strip()
        ]
        return {
            "dispatch_phase": DISPATCH_PHASE_FAILED,
            "check_retry_count": check_retry_count,
            "status": STATUS_CHECK_RETRIES_EXHAUSTED,
            "errors": [
                {
                    "type": STATUS_CHECK_RETRIES_EXHAUSTED,
                    "message": (
                        f"check retries exhausted ({check_retry_count}/"
                        f"{MAX_CHECK_RETRIES}) after {reason}: "
                        + (
                            "; ".join(feedback_bits[:5])
                            or "no additional feedback"
                        )
                    ),
                }
            ],
        }

    syntax_feedback = [
        str(item) for item in (state.get("syntax_feedback") or []) if str(item).strip()
    ]
    validation_feedback = [
        str(item)
        for item in (state.get("validation_feedback") or [])
        if str(item).strip()
    ]
    integration_feedback = [
        str(item)
        for item in (state.get("integration_feedback") or [])
        if str(item).strip()
    ]
    current = dict(state.get("current_task") or {})
    prompt_hints: list[str] = []
    if syntax_feedback:
        prompt_hints.append(
            "Syntax check failed. Fix these issues before continuing:\n"
            + "\n".join(f"- {item}" for item in syntax_feedback)
        )
    if validation_feedback:
        prompt_hints.append(
            "Task validation failed. The created/modified files did not "
            "complete the task. Fix these issues before continuing:\n"
            + "\n".join(f"- {item}" for item in validation_feedback)
        )
    if integration_feedback:
        prompt_hints.append(
            "Integration check failed. Fix these issues before continuing:\n"
            + "\n".join(f"- {item}" for item in integration_feedback)
        )
    if prompt_hints:
        # Enrich the dispatcher-assigned task so the coder prompt includes
        # the latest check feedback. Replace any prior CHECK FEEDBACK block
        # instead of appending forever across retries.
        existing = str(current.get("description") or "").rstrip()
        if _CHECK_FEEDBACK_MARKER in existing:
            existing = existing.split(_CHECK_FEEDBACK_MARKER, 1)[0].rstrip()
        hint_block = "\n\n".join(prompt_hints)
        current["description"] = (
            f"{existing}{_CHECK_FEEDBACK_MARKER}{hint_block}".strip()
            if existing
            else f"{_CHECK_FEEDBACK_MARKER.strip()}\n{hint_block}"
        )
        # Keep original acceptance criteria; check feedback lives in the
        # description so retries do not inflate criteria into an impossible
        # checklist for the validator.

    task_id = str(current.get("id") or "").strip() or "full_plan"
    completed = [
        str(item)
        for item in (state.get("completed_tasks") or [])
        if str(item) != task_id
    ]
    task_results = [
        dict(item)
        for item in (state.get("task_results") or [])
        if isinstance(item, dict) and str(item.get("task_id") or "") != task_id
    ]

    return {
        "dispatch_phase": DISPATCH_PHASE_RUNNING,
        "current_task": current,
        "pending_tasks": [
            dict(item)
            for item in (state.get("pending_tasks") or [])
            if isinstance(item, dict)
        ],
        "completed_tasks": completed,
        "task_results": task_results,
        "check_retry_count": check_retry_count + 1,
        "status": "coding",
        "errors": [
            {
                "type": reason,
                "message": (
                    "; ".join(
                        syntax_feedback + validation_feedback + integration_feedback
                    )
                    or f"retrying current task after {reason}"
                ),
            }
        ],
    }


def _advance_dispatch(state: WorkflowState) -> dict[str, Any]:
    """Record the finished coder task and assign the next one.

    After the final task passes validation, increments ``iteration``
    once for the completed task queue and moves into the integrating
    phase so the graph can run the project-wide integration check.

    Args:
        state: Workflow state after a coder attempt that passed syntax
            and validation.

    Returns:
        Partial state update for the next coder call or integration.
    """
    current = dict(state.get("current_task") or {})
    pending = [
        dict(item)
        for item in (state.get("pending_tasks") or [])
        if isinstance(item, dict)
    ]
    completed = [str(item) for item in (state.get("completed_tasks") or [])]
    task_results = [
        dict(item)
        for item in (state.get("task_results") or [])
        if isinstance(item, dict)
    ]

    task_id = str(current.get("id") or "").strip() or "full_plan"
    if task_id not in completed:
        completed.append(task_id)

    coder_result = dict(state.get("coder_result") or {})
    task_results.append({"task_id": task_id, "coder_result": coder_result})

    if pending:
        next_task, *rest = pending
        return {
            "dispatch_phase": DISPATCH_PHASE_RUNNING,
            "current_task": next_task,
            "pending_tasks": rest,
            "completed_tasks": completed,
            "task_results": task_results,
            "check_retry_count": 0,
            "syntax_check_passed": False,
            "syntax_feedback": [],
            "validation_passed": False,
            "validation_feedback": [],
            "integration_check_passed": False,
            "integration_feedback": [],
            "status": "coding",
        }

    # Full task queue finished: one iteration increment for this pass.
    iteration = int(state.get("iteration") or 0) + 1
    return {
        "dispatch_phase": DISPATCH_PHASE_INTEGRATING,
        "current_task": current,
        "pending_tasks": [],
        "completed_tasks": completed,
        "task_results": task_results,
        "coder_result": _aggregate_coder_result(task_results),
        "generated_files": list(state.get("generated_files") or []),
        "file_hashes": dict(state.get("file_hashes") or {}),
        "check_retry_count": 0,
        "syntax_check_passed": bool(state.get("syntax_check_passed")),
        "syntax_feedback": [],
        "validation_passed": bool(state.get("validation_passed")),
        "validation_feedback": [],
        "integration_check_passed": False,
        "integration_feedback": [],
        "iteration": iteration,
        "status": "integrating",
        "errors": [],
    }


def _finalize_after_integration(state: WorkflowState) -> dict[str, Any]:
    """Mark the dispatch pass complete after a successful integration check.

    Args:
        state: Workflow state after integration passed.

    Returns:
        Partial state update that hands off to the reviewer.
    """
    return {
        "dispatch_phase": DISPATCH_PHASE_DONE,
        "current_task": {},
        "pending_tasks": [],
        "completed_tasks": [str(item) for item in (state.get("completed_tasks") or [])],
        "task_results": [
            dict(item)
            for item in (state.get("task_results") or [])
            if isinstance(item, dict)
        ],
        "coder_result": dict(state.get("coder_result") or {}),
        "generated_files": list(state.get("generated_files") or []),
        "file_hashes": dict(state.get("file_hashes") or {}),
        "syntax_check_passed": bool(state.get("syntax_check_passed")),
        "syntax_feedback": [],
        "validation_passed": bool(state.get("validation_passed")),
        "validation_feedback": [],
        "integration_check_passed": True,
        "integration_feedback": [],
        "status": "reviewing",
        "errors": [],
    }


def dispatcher_node(state: WorkflowState) -> dict[str, Any]:
    """Assign planner tasks to the coder one at a time.

    On the first visit after planning, initializes the task queue. On
    later visits (after each coder call that passed syntax and
    validation), marks the finished task and either dispatches the next
    task or enters the integrating phase (incrementing ``iteration`` once
    when the full queue completes). Visits after a failed syntax,
    validation, or integration check keep the same task, bump
    ``check_retry_count``, and enrich its description with check feedback
    so the next coder prompt is tighter.

    Args:
        state: Shared workflow state containing ``plan`` and optional
            in-progress dispatch fields.

    Returns:
        Partial state update. Does not select the next graph node.
    """
    phase = str(state.get("dispatch_phase") or "")
    status = str(state.get("status") or "")

    if phase == DISPATCH_PHASE_INTEGRATING:
        if status == "integration_check_failed":
            return _retry_current_task(state, reason="integration_check_failed")
        if state.get("integration_check_passed") or status == "reviewing":
            return _finalize_after_integration(state)
        return {
            "dispatch_phase": DISPATCH_PHASE_INTEGRATING,
            "current_task": dict(state.get("current_task") or {}),
            "pending_tasks": list(state.get("pending_tasks") or []),
            "completed_tasks": list(state.get("completed_tasks") or []),
            "task_results": list(state.get("task_results") or []),
            "status": "integrating",
        }

    if phase == DISPATCH_PHASE_RUNNING:
        if status == "coder_failed":
            return {
                "dispatch_phase": DISPATCH_PHASE_FAILED,
                "status": "coder_failed",
                "current_task": dict(state.get("current_task") or {}),
                "pending_tasks": list(state.get("pending_tasks") or []),
                "completed_tasks": list(state.get("completed_tasks") or []),
                "task_results": list(state.get("task_results") or []),
                "errors": list(state.get("errors") or []),
            }
        if status == "syntax_check_failed":
            return _retry_current_task(state, reason="syntax_check_failed")
        if status == "validation_failed":
            return _retry_current_task(state, reason="validation_failed")
        if status == "integration_check_failed":
            return _retry_current_task(state, reason="integration_check_failed")
        return _advance_dispatch(state)

    if not state.get("plan"):
        return {
            "dispatch_phase": DISPATCH_PHASE_FAILED,
            "status": "dispatcher_failed",
            "errors": [
                {
                    "type": "invalid_input",
                    "message": "plan is required before dispatch",
                }
            ],
        }

    raw_plan = state["plan"]
    if not isinstance(raw_plan, dict):
        return {
            "dispatch_phase": DISPATCH_PHASE_FAILED,
            "status": "dispatcher_failed",
            "errors": [
                {
                    "type": "invalid_plan",
                    "message": "plan must be a dictionary",
                }
            ],
        }

    # Prefer full ProjectPlan parsing, but tolerate partial mock plans by
    # reading tasks directly when the complete schema is unavailable.
    tasks: list[ImplementationTask]
    try:
        plan = ProjectPlan.model_validate(raw_plan)
        tasks = list(plan.tasks)
    except (ValidationError, ValueError, TypeError):
        tasks = _parse_tasks(raw_plan)

    return _start_dispatch(tasks)


__all__ = [
    "DISPATCH_PHASE_DONE",
    "DISPATCH_PHASE_FAILED",
    "DISPATCH_PHASE_INTEGRATING",
    "DISPATCH_PHASE_RUNNING",
    "dispatcher_node",
    "topological_task_order",
]
