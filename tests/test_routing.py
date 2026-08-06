"""Tests for deterministic routing helpers."""

from __future__ import annotations

import copy

import pytest

from codegen_workflow.routing import (
    MAX_CHECK_RETRIES,
    MAX_ITERATIONS,
    STATUS_MAX_ITERATIONS,
    check_retry_limit_reached,
    iteration_limit_reached,
    route_after_coder_gate,
    route_after_dispatcher,
    route_after_initialize,
    route_after_integration_check,
    route_after_planner,
    route_after_reviewer_gate,
    route_after_syntax_check,
    route_after_validation,
    status_for_terminal_gate,
    validate_max_iterations,
)


def test_max_iterations_constant() -> None:
    """MAX_ITERATIONS must be exactly 15."""
    assert MAX_ITERATIONS == 15


def test_validate_max_iterations_range() -> None:
    """max_iterations must stay within the approved positive range."""
    assert validate_max_iterations(1) == 1
    assert validate_max_iterations(15) == 15
    with pytest.raises(ValueError):
        validate_max_iterations(0)
    with pytest.raises(ValueError):
        validate_max_iterations(16)


def test_route_after_initialize_success() -> None:
    """Valid initialization routes to the planner."""
    assert (
        route_after_initialize(
            {
                "status": "planning",
                "workflow_id": "wf",
                "workspace_path": "/tmp/wf",
            }
        )
        == "planner"
    )


def test_route_after_initialize_invalid_input() -> None:
    """invalid_input terminates before planning."""
    assert (
        route_after_initialize({"status": "invalid_input", "errors": [{"type": "x"}]})
        == "__end__"
    )


def test_planner_routes_to_dispatcher_on_success() -> None:
    """Successful planner output routes to the dispatcher."""
    assert (
        route_after_planner({"plan": {"project_name": "demo"}, "status": "coding"})
        == "dispatcher"
    )


def test_dispatcher_routes_to_coder_while_running() -> None:
    """Active dispatch with a coding status routes to the coder."""
    assert (
        route_after_dispatcher(
            {
                "dispatch_phase": "running",
                "status": "coding",
                "current_task": {"id": "T1"},
            }
        )
        == "coder"
    )


def test_dispatcher_routes_to_integration_when_integrating() -> None:
    """Completed task queue routes to integration check before review."""
    assert (
        route_after_dispatcher(
            {
                "dispatch_phase": "integrating",
                "status": "integrating",
                "current_task": {"id": "T1"},
            }
        )
        == "integration_check"
    )


def test_dispatcher_routes_to_reviewer_when_done() -> None:
    """Completed dispatch routes to the reviewer."""
    assert (
        route_after_dispatcher(
            {
                "dispatch_phase": "done",
                "status": "reviewing",
                "current_task": {},
            }
        )
        == "reviewer"
    )


def test_dispatcher_routes_to_end_on_coder_failure() -> None:
    """Dispatcher failures terminate the workflow."""
    assert (
        route_after_dispatcher(
            {
                "dispatch_phase": "failed",
                "status": "coder_failed",
            }
        )
        == "__end__"
    )


def test_planner_routes_to_end_on_failure() -> None:
    """Planner errors route to a terminal end state."""
    assert (
        route_after_planner(
            {
                "plan": {},
                "planner_errors": [{"type": "invalid"}],
                "status": "planner_failed",
            }
        )
        == "__end__"
    )


def test_syntax_check_pass_routes_to_validation() -> None:
    """Successful syntax check continues to per-task validation."""
    assert (
        route_after_syntax_check(
            {
                "syntax_check_passed": True,
                "syntax_feedback": [],
                "status": "syntax_ok",
            }
        )
        == "validation"
    )


def test_syntax_check_fail_routes_to_dispatcher() -> None:
    """Failed syntax check returns feedback to the dispatcher."""
    assert (
        route_after_syntax_check(
            {
                "syntax_check_passed": False,
                "syntax_feedback": ["app.py:1:1: invalid syntax"],
                "status": "syntax_check_failed",
                "iteration": 0,
                "check_retry_count": 1,
                "max_iterations": 15,
            }
        )
        == "dispatcher"
    )


def test_syntax_check_fail_still_routes_when_iteration_high() -> None:
    """Check failures do not consume the full-pass iteration budget."""
    assert (
        route_after_syntax_check(
            {
                "syntax_check_passed": False,
                "syntax_feedback": ["broken"],
                "status": "syntax_check_failed",
                "iteration": MAX_ITERATIONS,
                "max_iterations": MAX_ITERATIONS,
                "check_retry_count": 0,
            }
        )
        == "dispatcher"
    )


def test_validation_pass_routes_to_dispatcher() -> None:
    """Successful validation returns to the dispatcher for the next task."""
    assert (
        route_after_validation(
            {
                "validation_passed": True,
                "validation_feedback": [],
                "status": "validation_ok",
            }
        )
        == "dispatcher"
    )


def test_validation_fail_routes_to_dispatcher() -> None:
    """Failed validation returns feedback to the dispatcher."""
    assert (
        route_after_validation(
            {
                "validation_passed": False,
                "validation_feedback": ["Missing required endpoint"],
                "status": "validation_failed",
                "iteration": 0,
                "check_retry_count": 2,
                "max_iterations": 15,
            }
        )
        == "dispatcher"
    )


def test_check_retry_limit_helper() -> None:
    """Check-retry budget is independent of the full-pass iteration counter."""
    assert check_retry_limit_reached({"check_retry_count": 0}) is False
    assert check_retry_limit_reached({"check_retry_count": MAX_CHECK_RETRIES}) is True
    assert (
        iteration_limit_reached(
            {"iteration": 0, "max_iterations": MAX_ITERATIONS, "check_retry_count": 99}
        )
        is False
    )


def test_integration_check_pass_routes_to_dispatcher() -> None:
    """Successful integration check returns to the dispatcher to finalize."""
    assert (
        route_after_integration_check(
            {
                "integration_check_passed": True,
                "integration_feedback": [],
                "status": "reviewing",
            }
        )
        == "dispatcher"
    )


def test_integration_check_fail_routes_to_dispatcher() -> None:
    """Failed integration check returns feedback to the dispatcher."""
    assert (
        route_after_integration_check(
            {
                "integration_check_passed": False,
                "integration_feedback": ["API path mismatch"],
                "status": "integration_check_failed",
                "iteration": 1,
                "max_iterations": 4,
            }
        )
        == "dispatcher"
    )


def test_coder_approval_routes_to_reviewer() -> None:
    """Coder-gate approve must go to the reviewer."""
    state = {"coder_human_decision": {"decision": "approve"}, "iteration": 1}
    assert route_after_coder_gate(state) == "reviewer"


def test_coder_request_changes_routes_to_planner() -> None:
    """Coder-gate request_changes enters planner revision mode."""
    state = {
        "coder_human_decision": {"decision": "request_changes"},
        "iteration": 1,
        "max_iterations": 4,
    }
    assert route_after_coder_gate(state) == "planner"


def test_coder_abort_routes_to_end() -> None:
    """Coder-gate abort terminates the workflow."""
    state = {"coder_human_decision": {"decision": "abort"}, "iteration": 1}
    assert route_after_coder_gate(state) == "__end__"


def test_reviewer_approval_routes_to_packaging() -> None:
    """Reviewer-gate approve routes to packaging."""
    state = {"reviewer_human_decision": {"decision": "approve"}, "iteration": 1}
    assert route_after_reviewer_gate(state) == "package_project"


def test_reviewer_request_changes_routes_to_planner() -> None:
    """Reviewer-gate request_changes enters planner revision mode."""
    state = {
        "reviewer_human_decision": {"decision": "request_changes"},
        "iteration": 1,
        "max_iterations": 4,
    }
    assert route_after_reviewer_gate(state) == "planner"


def test_reviewer_abort_routes_to_end() -> None:
    """Reviewer-gate abort terminates the workflow."""
    state = {"reviewer_human_decision": {"decision": "abort"}, "iteration": 1}
    assert route_after_reviewer_gate(state) == "__end__"


def test_iteration_limit_blocks_coder_loop() -> None:
    """Loop-back from coder gate ends at the iteration limit."""
    state = {
        "coder_human_decision": {"decision": "request_changes"},
        "iteration": MAX_ITERATIONS,
        "max_iterations": MAX_ITERATIONS,
    }
    assert iteration_limit_reached(state) is True
    assert route_after_coder_gate(state) == "__end__"
    assert status_for_terminal_gate("coder", state) == STATUS_MAX_ITERATIONS


def test_iteration_limit_blocks_reviewer_loop() -> None:
    """Loop-back from reviewer gate ends at the iteration limit."""
    state = {
        "reviewer_human_decision": {"decision": "request_changes"},
        "iteration": MAX_ITERATIONS,
        "max_iterations": MAX_ITERATIONS,
    }
    assert route_after_reviewer_gate(state) == "__end__"
    assert status_for_terminal_gate("reviewer", state) == STATUS_MAX_ITERATIONS


def test_routing_functions_do_not_mutate_state() -> None:
    """Routing helpers are pure and leave the input mapping unchanged."""
    original = {
        "plan": {"project_name": "demo"},
        "status": "coding",
        "coder_human_decision": {"decision": "approve"},
        "iteration": 1,
        "max_iterations": 4,
        "workflow_id": "wf",
        "workspace_path": "/tmp/wf",
        "syntax_check_passed": True,
        "validation_passed": True,
        "integration_check_passed": True,
    }
    snapshot = copy.deepcopy(original)
    route_after_planner(original)  # type: ignore[arg-type]
    route_after_coder_gate(original)  # type: ignore[arg-type]
    route_after_initialize(original)  # type: ignore[arg-type]
    route_after_syntax_check(original)  # type: ignore[arg-type]
    route_after_validation(original)  # type: ignore[arg-type]
    route_after_integration_check(original)  # type: ignore[arg-type]
    assert original == snapshot
