"""Deterministic routing helpers for the code-generation graph.

Agent nodes return state updates only. They never select their own
successor. Conditional edges in the graph call these pure functions.

Routing functions must not mutate state.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast

from codegen_workflow.state import WorkflowState

# Hard upper bound on completed full task-queue passes (and human revision
# loops). Check-stage retries do not consume this budget.
MAX_ITERATIONS = 15

# Approved inclusive range for ``max_iterations`` overrides.
MIN_MAX_ITERATIONS = 1
MAX_MAX_ITERATIONS = 15

# Hard upper bound on syntax/validation/integration retries for the
# current task within one dispatch pass.
MAX_CHECK_RETRIES = 15

# Explicit terminal / lifecycle statuses used by the workflow.
STATUS_INVALID_INPUT = "invalid_input"
STATUS_PLANNER_FAILED = "planner_failed"
STATUS_CODER_FAILED = "coder_failed"
STATUS_SYNTAX_CHECK_FAILED = "syntax_check_failed"
STATUS_VALIDATION_FAILED = "validation_failed"
STATUS_INTEGRATION_CHECK_FAILED = "integration_check_failed"
STATUS_REVIEWER_FAILED = "reviewer_failed"
STATUS_ABORTED = "aborted"
STATUS_MAX_ITERATIONS = "max_iterations_reached"
STATUS_CHECK_RETRIES_EXHAUSTED = "check_retries_exhausted"
STATUS_PACKAGING_FAILED = "packaging_failed"
STATUS_COMPLETED = "completed"

# Named graph targets used by conditional edges.
InitNext = Literal["planner", "__end__"]
CoderGateNext = Literal["reviewer", "planner", "__end__"]
ReviewerGateNext = Literal["package_project", "planner", "__end__"]
PlannerNext = Literal["dispatcher", "__end__"]
DispatcherNext = Literal["coder", "integration_check", "reviewer", "__end__"]
SyntaxCheckNext = Literal["validation", "dispatcher", "__end__"]
ValidationNext = Literal["dispatcher", "__end__"]
IntegrationCheckNext = Literal["dispatcher", "__end__"]


def validate_max_iterations(value: int) -> int:
    """Validate that ``max_iterations`` is within the approved range.

    Args:
        value: Proposed maximum implementation-attempt count.

    Returns:
        The validated positive integer.

    Raises:
        ValueError: If ``value`` is outside
            ``[MIN_MAX_ITERATIONS, MAX_MAX_ITERATIONS]``.
    """
    if value < MIN_MAX_ITERATIONS or value > MAX_MAX_ITERATIONS:
        raise ValueError(
            f"max_iterations must be between {MIN_MAX_ITERATIONS} and {MAX_MAX_ITERATIONS}, got {value}"
        )
    return value


def _decision_value(raw: Mapping[str, object] | None) -> str:
    """Extract a normalized decision string from a human decision dict.

    Args:
        raw: Decision payload from a human gate, if present.

    Returns:
        Lower-cased decision string, or empty string when missing.
    """
    if not raw:
        return ""
    value = raw.get("decision", "")
    if isinstance(value, str):
        return value.strip().lower()
    return ""


def iteration_limit_reached(state: Mapping[str, Any]) -> bool:
    """Return whether the workflow has exhausted its full-pass budget.

    ``iteration`` counts completed task-queue passes (and revision loops),
    not per-task syntax/validation retries.

    Args:
        state: Current workflow state.

    Returns:
        True when ``iteration`` is greater than or equal to
        ``max_iterations`` (defaulting to :data:`MAX_ITERATIONS`).
    """
    iteration = int(state.get("iteration") or 0)
    max_iterations = int(state.get("max_iterations") or MAX_ITERATIONS)
    return iteration >= max_iterations


def check_retry_limit_reached(state: Mapping[str, Any]) -> bool:
    """Return whether the current task has exhausted check-stage retries.

    Args:
        state: Current workflow state.

    Returns:
        True when ``check_retry_count`` is greater than or equal to
        :data:`MAX_CHECK_RETRIES`.
    """
    return int(state.get("check_retry_count") or 0) >= MAX_CHECK_RETRIES


def route_after_initialize(state: WorkflowState) -> InitNext:
    """Route after workspace initialization.

    Args:
        state: Current workflow state after ``initialize_workspace``.

    Returns:
        ``\"planner\"`` on success, otherwise ``\"__end__\"`` for
        ``invalid_input`` and other initialization failures.
    """
    status = str(state.get("status") or "")
    if status == STATUS_INVALID_INPUT:
        return "__end__"
    if not state.get("workspace_path") or not state.get("workflow_id"):
        return "__end__"
    return "planner"


def route_after_planner(state: WorkflowState) -> PlannerNext:
    """Route after the planner node completes.

    Normal routing is planner → dispatcher. A planner failure with
    recorded errors routes to a terminal end state.

    Args:
        state: Current workflow state after the planner node.

    Returns:
        ``\"dispatcher\"`` on success, otherwise ``\"__end__\"``.
    """
    planner_errors = state.get("planner_errors") or []
    status = str(state.get("status") or "")
    if planner_errors or status in {
        STATUS_PLANNER_FAILED,
        "failed",
        "error",
        STATUS_INVALID_INPUT,
    }:
        return "__end__"
    if not state.get("plan"):
        return "__end__"
    return "dispatcher"


def route_after_dispatcher(state: WorkflowState) -> DispatcherNext:
    """Route after the dispatcher assigns or completes plan tasks.

    Args:
        state: Current workflow state after the dispatcher node.

    Returns:
        ``\"coder\"`` when a task is ready, ``\"integration_check\"``
        when every task in the pass passed syntax and validation,
        ``\"reviewer\"`` when the dispatch pass is fully done after
        integration, otherwise ``\"__end__\"``.
    """
    status = str(state.get("status") or "")
    phase = str(state.get("dispatch_phase") or "")
    if status in {
        STATUS_CODER_FAILED,
        "dispatcher_failed",
        STATUS_PLANNER_FAILED,
        STATUS_INVALID_INPUT,
        STATUS_MAX_ITERATIONS,
        STATUS_CHECK_RETRIES_EXHAUSTED,
        "failed",
        "error",
    }:
        return "__end__"
    if phase == "failed":
        return "__end__"
    if status == "integrating" or phase == "integrating":
        return "integration_check"
    if status == "reviewing" or phase == "done":
        return "reviewer"
    if status == "coding" or phase == "running":
        return "coder"
    return "__end__"


def route_after_syntax_check(state: WorkflowState) -> SyntaxCheckNext:
    """Route after the deterministic syntax-check node.

    Args:
        state: Current workflow state after ``syntax_check``.

    Returns:
        ``\"validation\"`` on success, ``\"dispatcher\"`` when syntax
        fails (dispatcher owns retry vs exhaustion), otherwise
        ``\"__end__\"``.
    """
    if state.get("syntax_check_passed"):
        return "validation"
    status = str(state.get("status") or "")
    if status in {STATUS_INVALID_INPUT, STATUS_CODER_FAILED, "failed", "error"}:
        return "__end__"
    return "dispatcher"


def route_after_validation(state: WorkflowState) -> ValidationNext:
    """Route after the per-task validation node.

    Both pass and fail return to the dispatcher so it can either advance
    to the next task, retry the current task with ``validation_feedback``,
    or terminate when check retries are exhausted.

    Args:
        state: Current workflow state after ``validation``.

    Returns:
        ``\"dispatcher\"`` when work should continue, otherwise
        ``\"__end__\"``.
    """
    if state.get("validation_passed"):
        return "dispatcher"
    status = str(state.get("status") or "")
    if status in {STATUS_INVALID_INPUT, STATUS_CODER_FAILED, "failed", "error"}:
        return "__end__"
    return "dispatcher"


def route_after_integration_check(state: WorkflowState) -> IntegrationCheckNext:
    """Route after the integration-check node.

    Integration runs only after every plan task has passed syntax and
    validation. Both pass and fail return to the dispatcher so it can
    either finalize the pass for review, retry with
    ``integration_feedback``, or terminate when check retries are
    exhausted.

    Args:
        state: Current workflow state after ``integration_check``.

    Returns:
        ``\"dispatcher\"`` when work should continue, otherwise
        ``\"__end__\"``.
    """
    if state.get("integration_check_passed"):
        return "dispatcher"
    status = str(state.get("status") or "")
    if status in {STATUS_INVALID_INPUT, STATUS_CODER_FAILED, "failed", "error"}:
        return "__end__"
    return "dispatcher"


def route_after_coder_gate(state: WorkflowState) -> CoderGateNext:
    """Route after the coder human-approval gate.

    Decisions:

    * ``approve`` → reviewer
    * ``request_changes`` → planner (revision mode, unless iteration limit)
    * ``abort`` → END

    When a loop-back decision would continue past ``max_iterations``,
    routing ends with ``max_iterations_reached`` (status set by the gate).

    Args:
        state: Current workflow state after the coder human gate.

    Returns:
        Next node name or ``\"__end__\"``.
    """
    decision = _decision_value(state.get("coder_human_decision"))

    if decision == "abort":
        return "__end__"
    if decision == "approve":
        return "reviewer"

    if decision == "request_changes" and iteration_limit_reached(state):
        return "__end__"

    if decision == "request_changes":
        return "planner"

    # Unknown or missing decisions are treated as terminal abort.
    return "__end__"


def route_after_reviewer_gate(state: WorkflowState) -> ReviewerGateNext:
    """Route after the reviewer human-approval gate.

    Decisions:

    * ``approve`` → package_project
    * ``request_changes`` → planner (revision mode, unless iteration limit)
    * ``abort`` → END

    Args:
        state: Current workflow state after the reviewer human gate.

    Returns:
        Next node name or ``\"__end__\"``.
    """
    decision = _decision_value(state.get("reviewer_human_decision"))

    if decision == "abort":
        return "__end__"
    if decision == "approve":
        return "package_project"

    if decision == "request_changes" and iteration_limit_reached(state):
        return "__end__"

    if decision == "request_changes":
        return "planner"

    return "__end__"


def status_for_terminal_gate(
    gate: Literal["coder", "reviewer"],
    state: Mapping[str, object],
) -> str:
    """Derive the status string after a human-gate decision.

    Args:
        gate: Which human gate produced the decision.
        state: Current workflow state.

    Returns:
        Status label such as ``aborted``, ``max_iterations_reached``, or
        ``awaiting_review``.
    """
    decision_key = (
        "coder_human_decision" if gate == "coder" else "reviewer_human_decision"
    )
    decision_raw = state.get(decision_key)
    decision = _decision_value(
        cast(Mapping[str, object], decision_raw)
        if isinstance(decision_raw, Mapping)
        else None
    )
    if decision == "abort":
        return STATUS_ABORTED
    if decision == "request_changes" and iteration_limit_reached(state):
        return STATUS_MAX_ITERATIONS
    if decision == "request_changes":
        return "planning"
    if gate == "coder" and decision == "approve":
        return "awaiting_review"
    if gate == "reviewer" and decision == "approve":
        return "packaging"
    status = state.get("status")
    if isinstance(status, str) and status:
        return status
    return "unknown"
