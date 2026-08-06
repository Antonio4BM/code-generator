"""Shared typed state for the code-generation workflow.

The graph stores structured artifacts explicitly. A message list is not
used as the primary state representation.

State invariants:

- ``workflow_id`` and ``workspace_path`` are immutable after initialization.
- ``iteration`` increments once when the dispatcher finishes a full
  task-dispatch attempt (all plan tasks for that pass).
- ``check_retry_count`` tracks syntax/validation/integration retries for
  the active task and resets when the dispatcher advances to the next
  task; it does not affect ``iteration``.
- ``feedback_history`` is append-only.
- Agent nodes return partial state updates only.
- ``plan`` is always the authoritative complete project plan.
- ``previous_plan`` / ``plan_diff`` describe the latest planner revision
  and stay available through review; a new ``change_request``
  clears stale revision fields before the next planner revision.
- ``current_task`` is set by the dispatcher for the active coder call.
- ``syntax_check_passed`` / ``validation_passed`` /
  ``integration_check_passed`` flag whether the latest check stages
  succeeded.
- ``syntax_feedback`` / ``validation_feedback`` /
  ``integration_feedback`` carry repair hints back to the dispatcher
  when a check fails.
"""

from __future__ import annotations

from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    """Typed LangGraph state for one user software request.

    Attributes:
        user_request: Plain-text software requirement from the caller.
        workflow_id: UUID identifying this workflow run (aligned with
            the LangGraph ``thread_id`` when practical).
        workspace_path: Absolute path to the isolated workspace root.
        plan: Validated project plan produced by the planner.
        previous_plan: Authoritative plan before the latest revision.
        change_request: Latest human-requested structural modification.
        plan_diff: Deterministic manifest diff for the latest revision.
        planner_feedback: Feedback strings used when replanning.
        current_task: Task payload the dispatcher assigned to the coder.
        pending_tasks: Remaining task payloads awaiting dispatch.
        completed_tasks: Task ids finished in the active dispatch pass.
        task_results: Per-task coder summaries for the active pass.
        dispatch_phase: Dispatcher lifecycle (``running`` / ``done`` /
            ``failed``).
        generated_files: Relative paths of files written by the coder.
        file_hashes: SHA-256 hashes keyed by generated file path.
        coder_result: Structured summary from the latest coder iteration.
        syntax_check_passed: Whether the latest syntax check succeeded.
        syntax_feedback: Repair hints when syntax checking fails.
        validation_passed: Whether the latest per-task validation
            succeeded.
        validation_feedback: Repair hints when task validation fails.
        integration_check_passed: Whether the latest integration check
            succeeded.
        integration_feedback: Repair hints when integration checking
            fails.
        review_report: Structured report from the reviewer agent.
        feedback_history: Append-only log of human gate decisions.
        coder_human_decision: Latest decision from the coder human gate.
        reviewer_human_decision: Latest decision from the reviewer gate.
        iteration: Number of completed full task-queue dispatch passes.
        max_iterations: Hard upper bound on full dispatch passes /
            revision loops.
        check_retry_count: Syntax/validation/integration retries for the
            active task within the current pass.
        status: Current workflow lifecycle status string.
        artifact_path: Path to the final ZIP archive when packaged.
        artifact_hash: SHA-256 digest of the packaged archive.
        errors: Typed error records accumulated during the run.
        planner_errors: Planner-specific error records, if any.
    """

    user_request: str
    workflow_id: str
    workspace_path: str
    plan: dict[str, Any]
    previous_plan: dict[str, Any]
    change_request: dict[str, Any]
    plan_diff: dict[str, Any]
    planner_feedback: list[str]
    current_task: dict[str, Any]
    pending_tasks: list[dict[str, Any]]
    completed_tasks: list[str]
    task_results: list[dict[str, Any]]
    dispatch_phase: str
    generated_files: list[str]
    file_hashes: dict[str, str]
    coder_result: dict[str, Any]
    syntax_check_passed: bool
    syntax_feedback: list[str]
    validation_passed: bool
    validation_feedback: list[str]
    integration_check_passed: bool
    integration_feedback: list[str]
    review_report: dict[str, Any]
    feedback_history: list[dict[str, Any]]
    coder_human_decision: dict[str, Any]
    reviewer_human_decision: dict[str, Any]
    iteration: int
    max_iterations: int
    check_retry_count: int
    status: str
    artifact_path: str | None
    artifact_hash: str | None
    errors: list[dict[str, Any]]
    planner_errors: list[dict[str, Any]]
