"""Pydantic schemas for per-task validation reports."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


def _coerce_bool(value: Any) -> bool:
    """Coerce common LLM boolean spellings into a real bool.

    Args:
        value: Raw model value (bool, string, or numeric).

    Returns:
        Normalized boolean.

    Raises:
        ValueError: If ``value`` cannot be interpreted as a boolean.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "pass", "passed", "yes", "y", "ok", "1"}:
            return True
        if lowered in {"false", "fail", "failed", "no", "n", "0"}:
            return False
    raise ValueError(f"cannot coerce {value!r} to bool")


class ValidationReport(BaseModel):
    """Outcome of comparing coder file changes against a task description.

    Attributes:
        passed: Whether the task is considered complete.
        feedback: Actionable repair hints when validation fails.
        criteria_results: Per acceptance-criterion pass/fail keyed by index
            or stable id.
        reviewed_files: Relative paths inspected during validation.
        summary: Short human-readable validation summary.
    """

    passed: bool = Field(..., description="Whether the task completed successfully.")
    feedback: list[str] = Field(
        default_factory=list,
        description="Repair hints describing what the task files still miss.",
    )
    criteria_results: dict[str, bool] = Field(
        default_factory=dict,
        description=(
            "Per acceptance-criterion evaluation results. Keys are criterion "
            "ids; values MUST be JSON booleans true/false (not 'pass'/'fail')."
        ),
    )
    reviewed_files: list[str] = Field(
        default_factory=list,
        description="Relative paths of created/modified files that were reviewed.",
    )
    summary: str = Field(..., min_length=1, description="Short validation summary.")

    @field_validator("passed", mode="before")
    @classmethod
    def coerce_passed(cls, value: Any) -> bool:
        """Accept common LLM spellings for the overall pass flag."""
        return _coerce_bool(value)

    @field_validator("criteria_results", mode="before")
    @classmethod
    def coerce_criteria_results(cls, value: Any) -> dict[str, bool]:
        """Normalize criteria maps and coerce string pass/fail values.

        Args:
            value: Raw criteria payload from the model.

        Returns:
            Mapping of criterion id → boolean.
        """
        if value is None:
            return {}
        if isinstance(value, list):
            normalized: dict[str, bool] = {}
            for index, item in enumerate(value):
                if isinstance(item, dict):
                    key = str(
                        item.get("criterion_id")
                        or item.get("id")
                        or item.get("key")
                        or index
                    )
                    raw = item.get("passed", item.get("result", item.get("value")))
                    normalized[key] = _coerce_bool(raw)
                else:
                    normalized[str(index)] = _coerce_bool(item)
            return normalized
        if isinstance(value, dict):
            return {str(key): _coerce_bool(raw) for key, raw in value.items()}
        raise ValueError(f"unsupported criteria_results payload: {type(value)!r}")
