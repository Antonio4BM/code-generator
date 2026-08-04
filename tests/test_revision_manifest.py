"""Tests for plan-revision structural helpers used by the reviewer."""

from __future__ import annotations

from codegen_workflow.revision import evaluate_manifest_revision


def test_added_file_present_passes_structural_check() -> None:
    """Added files that exist do not fail structural revision checks."""
    report = evaluate_manifest_revision(
        {"src/app.py", "src/auth.py"},
        {"added": ["src/auth.py"], "removed": [], "retained": ["src/app.py"]},
    )
    assert report is not None
    assert report["missing_added"] == []
    assert report["successfully_added"] == ["src/auth.py"]


def test_added_file_missing_fails_structural_check() -> None:
    """Missing added files are reported."""
    report = evaluate_manifest_revision(
        {"src/app.py"},
        {"added": ["src/auth.py"], "removed": [], "retained": ["src/app.py"]},
    )
    assert report is not None
    assert report["missing_added"] == ["src/auth.py"]


def test_removed_file_deleted_passes_structural_check() -> None:
    """Removed files absent from the workspace pass."""
    report = evaluate_manifest_revision(
        {"src/app.py"},
        {"added": [], "removed": ["src/payments.py"], "retained": ["src/app.py"]},
    )
    assert report is not None
    assert report["still_present"] == []
    assert report["successfully_removed"] == ["src/payments.py"]


def test_removed_file_still_present_fails_structural_check() -> None:
    """Removed files that remain on disk fail."""
    report = evaluate_manifest_revision(
        {"src/app.py", "src/payments.py"},
        {"added": [], "removed": ["src/payments.py"], "retained": ["src/app.py"]},
    )
    assert report is not None
    assert report["still_present"] == ["src/payments.py"]


def test_no_structural_change_skips_manifest_revision() -> None:
    """Empty plan diffs skip structural revision evaluation."""
    assert evaluate_manifest_revision({"src/app.py"}, {}) is None
    assert evaluate_manifest_revision({"src/app.py"}, {"added": [], "removed": []}) is None
