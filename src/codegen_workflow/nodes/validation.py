"""Per-task validation node comparing coder changes to the task description.

This node runs after a successful syntax check. It inspects the files the
coder created or modified for the active dispatcher task and evaluates
whether they satisfy the task description and acceptance criteria.

Failures set ``validation_passed`` to ``False`` and populate
``validation_feedback`` so the dispatcher can retry the same task with a
tighter prompt. The node never selects the next graph edge.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from codegen_workflow.schemas.validation import ValidationReport
from codegen_workflow.state import WorkflowState
from codegen_workflow.workspace import candidate_dir

logger = logging.getLogger(__name__)

DEFAULT_VALIDATION_MODEL = os.environ.get("VALIDATION_MODEL", "gpt-4o-mini")

# Soft stub / placeholder markers that indicate incomplete work.
_STUB_MARKERS = (
    "todo: implement",
    "not implemented",
    "pass  # stub",
    "raise NotImplementedError",
    "// TODO",
    "/* TODO",
    "goes here",
    "logic to refresh",
)

_MIN_NONEMPTY_BYTES = 8

_MAX_FILE_CHARS_FOR_PROMPT = 6_000
_MAX_FILES_FOR_PROMPT = 12

SYSTEM_PROMPT = """\
You are a practical task-completion validator for a greenfield
code-generation workflow. You receive one implementation task and the
task files (including files that already existed and were not modified
in the latest coder attempt).

Decide whether those files complete the task description and every
acceptance criterion. Focus only on this task — do not judge unrelated
project-wide integration.

Rules:
- passed=true when the files contain clear evidence for each acceptance
  criterion. For UI/API CRUD, evidence means controls or handlers plus
  corresponding create/read/update/delete requests or routes.
- Prefer passed=true when the required behavior is present even if the
  implementation is simple or imperfect (styling, naming, or polish do
  not fail the task).
- passed=false only when a required behavior is actually absent, stubbed,
  contradicted, or clearly non-functional in the provided files.
- Do NOT claim something is missing when the provided files already show
  that behavior (for example an updateDevice/editDevice handler with a
  PUT /api/devices call, or a matching Flask PUT route).
- feedback must be concrete and actionable: name the missing behavior,
  which file is wrong or incomplete, and what still needs to be done.
- criteria_results values MUST be JSON booleans true or false only.
  Never use strings such as "pass", "fail", "yes", or "no".
- Do not invent files that were not provided. Do not require work outside
  the task scope.
"""

# Retry feedback appended to task descriptions must not be judged as
# acceptance criteria by the validation model.
_CHECK_FEEDBACK_MARKER = "\n\n--- CHECK FEEDBACK ---\n"


class ValidationModel(Protocol):
    """Minimal protocol for structured-output chat models."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        """Bind a structured output schema."""

    def invoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
        """Invoke the model."""


def create_validation_llm(
    *,
    model_name: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Create the default Azure chat model used by the validation node.

    Args:
        model_name: Optional Azure deployment name.
        temperature: Sampling temperature.

    Returns:
        A chat model instance.
    """
    from codegen_workflow.llm import create_azure_chat_model

    return create_azure_chat_model(
        model_name=model_name or DEFAULT_VALIDATION_MODEL,
        temperature=temperature,
    )


def _normalize(path: str) -> str:
    """Normalize a relative path to posix form without a leading ``./``.

    Args:
        path: Raw relative path string.

    Returns:
        Normalized posix relative path.
    """
    return path.replace("\\", "/").lstrip("./")


def _task_changed_files(coder_result: dict[str, Any]) -> list[str]:
    """Collect unique created and modified paths from a coder result.

    Args:
        coder_result: Latest coder result dictionary.

    Returns:
        Ordered unique relative paths the coder created or modified.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for key in ("created_files", "modified_files"):
        for raw in coder_result.get(key) or []:
            path = _normalize(str(raw))
            if not path or path in seen:
                continue
            seen.add(path)
            ordered.append(path)
    return ordered


def _expected_task_files(current_task: dict[str, Any]) -> list[str]:
    """Return normalized expected file paths from the active task.

    Args:
        current_task: Dispatcher-assigned task payload.

    Returns:
        Ordered unique relative paths declared on the task.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in current_task.get("files") or []:
        path = _normalize(str(raw))
        if not path or path in seen:
            continue
        seen.add(path)
        ordered.append(path)
    return ordered


def _read_candidate_file(candidate: Path, relative: str) -> str | None:
    """Read a UTF-8 candidate file, returning ``None`` on failure.

    Args:
        candidate: Absolute candidate directory.
        relative: Relative posix path.

    Returns:
        File contents, or ``None`` when unreadable.
    """
    path = candidate / relative
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def collect_deterministic_validation_feedback(
    candidate: Path,
    *,
    current_task: dict[str, Any],
    coder_result: dict[str, Any],
) -> list[str]:
    """Run deterministic checks that the task files exist and look finished.

    Expected task files may already exist from a prior attempt. On patch
    retries the coder often touches only a subset of those files, so
    presence on disk is enough — they do not need to appear in this
    attempt's created/modified list.

    Args:
        candidate: Absolute candidate workspace directory.
        current_task: Active dispatcher task payload.
        coder_result: Latest coder result for the task attempt.

    Returns:
        Feedback strings describing deterministic validation failures.
    """
    feedback: list[str] = []
    changed = _task_changed_files(coder_result)
    expected = _expected_task_files(current_task)

    missing_expected = [
        path for path in expected if not (candidate / path).is_file()
    ]
    if not changed and expected and missing_expected:
        feedback.append(
            "Coder reported no created or modified files, but the task "
            f"requires missing files: {', '.join(missing_expected)}. "
            "Create or update those files."
        )
    elif not changed and not expected:
        feedback.append(
            "Coder reported no created or modified files for this task. "
            "Implement the task description and write the required files."
        )

    # Inspect expected files and any other files the coder claimed to touch.
    review_paths: list[str] = []
    seen_paths: set[str] = set()
    for path in expected + changed:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        review_paths.append(path)

    for path in review_paths:
        absolute = candidate / path
        if not absolute.is_file():
            if path in expected:
                feedback.append(
                    f"Task requires file {path}, but it is missing from the "
                    "candidate workspace. Create it as part of this task."
                )
            else:
                feedback.append(
                    f"Coder claimed to create/modify {path}, but the file is "
                    "missing on disk. Write the file or remove the false claim."
                )
            continue
        try:
            size = absolute.stat().st_size
        except OSError as exc:
            feedback.append(f"{path}: unable to stat file ({exc})")
            continue
        if size < _MIN_NONEMPTY_BYTES:
            feedback.append(
                f"{path}: file is empty or nearly empty. Implement the "
                "required task behavior instead of leaving a stub."
            )
            continue
        source = _read_candidate_file(candidate, path)
        if source is None:
            feedback.append(f"{path}: unable to read file contents for validation.")
            continue
        lowered = source.lower()
        if "\n" not in source and "\\n" in source:
            feedback.append(
                f"{path}: file content looks escape-corrupted (literal \\n "
                "with no real newlines). Rewrite the file with real line "
                "breaks and unescaped quotes."
            )
            continue
        for marker in _STUB_MARKERS:
            if marker.lower() in lowered:
                feedback.append(
                    f"{path}: contains incomplete marker {marker!r}. Replace "
                    "placeholders with a working implementation for this task."
                )
                break

    seen: set[str] = set()
    unique: list[str] = []
    for item in feedback:
        text = item.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)

    contents: dict[str, str] = {}
    for path in expected + changed:
        if path in contents:
            continue
        source = _read_candidate_file(candidate, path)
        if source is not None:
            contents[path] = source
    for item in collect_crud_requirement_feedback(
        current_task=current_task,
        file_contents=contents,
    ):
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def _compact_code(text: str) -> str:
    """Lowercase code with separators removed for token matching."""
    return (
        text.lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
        .replace("'", "")
        .replace('"', "")
    )


def collect_crud_requirement_feedback(
    *,
    current_task: dict[str, Any],
    file_contents: dict[str, str],
) -> list[str]:
    """Fail when acceptance criteria require CRUD that files do not implement.

    Args:
        current_task: Active dispatcher task payload.
        file_contents: Relative path → file text for this task.

    Returns:
        Feedback strings for missing create/update/delete evidence.
    """
    if not file_contents:
        return []

    # Prefer description + acceptance criteria. Titles often start with
    # "Create …" and must not alone imply create-user/create-device CRUD.
    requirements = " ".join(
        [
            _strip_check_feedback(str(current_task.get("description") or "")),
            " ".join(
                str(item)
                for item in (current_task.get("acceptance_criteria") or [])
                if str(item)
            ),
        ]
    ).lower()
    if not requirements.strip():
        return []

    blob = "\n".join(file_contents.values())
    compact = _compact_code(blob)
    feedback: list[str] = []

    def _needs(entity: str, *verbs: str) -> bool:
        """True when a verb appears near the entity in requirements text."""
        for verb in verbs:
            if re.search(
                rf"{verb}\w*.{{0,40}}{entity}",
                requirements,
                flags=re.IGNORECASE,
            ):
                return True
            if re.search(
                rf"{entity}\w*.{{0,40}}{verb}",
                requirements,
                flags=re.IGNORECASE,
            ):
                return True
        return False

    checks: list[tuple[bool, bool, str]] = [
        (
            _needs("user", "creat", "add"),
            any(token in compact for token in ("createuser", "adduser", "submituser"))
            and "post" in blob.lower()
            and "/api/users" in blob.lower(),
            "User create UI/API wiring is missing. Add a create-user control "
            "and a POST /api/users call, then refresh the list.",
        ),
        (
            _needs("user", "updat", "edit"),
            any(token in compact for token in ("updateuser", "edituser", "submituseredit"))
            and "put" in blob.lower()
            and "/api/users" in blob.lower(),
            "User update UI/API wiring is missing. Add edit-user controls "
            "and a PUT /api/users/{id} call, then refresh the list.",
        ),
        (
            _needs("user", "delet", "remov"),
            ("deleteuser" in compact or "removeuser" in compact)
            and "delete" in blob.lower()
            and "/api/users" in blob.lower(),
            "User delete UI/API wiring is missing. Add delete-user controls "
            "and a DELETE /api/users/{id} call, then refresh the list.",
        ),
        (
            _needs("device", "creat", "add"),
            any(
                token in compact
                for token in ("createdevice", "adddevice", "submitdevice")
            )
            and "post" in blob.lower()
            and "/api/devices" in blob.lower(),
            "Device create UI/API wiring is missing. Add create-device form "
            "fields and a POST /api/devices call, then refresh the list.",
        ),
        (
            _needs("device", "updat", "edit"),
            any(
                token in compact
                for token in ("updatedevice", "editdevice", "submitdeviceedit")
            )
            and "put" in blob.lower()
            and "/api/devices" in blob.lower(),
            "Device update UI/API wiring is missing. Add edit-device controls "
            "and a PUT /api/devices/{id} call, then refresh the list.",
        ),
        (
            _needs("device", "delet", "remov"),
            ("deletedevice" in compact or "removedevice" in compact)
            and "delete" in blob.lower()
            and "/api/devices" in blob.lower(),
            "Device delete UI/API wiring is missing. Add delete-device "
            "controls and a DELETE /api/devices/{id} call, then refresh "
            "the list.",
        ),
    ]

    for required, present, message in checks:
        if required and not present:
            feedback.append(message)

    # Common incomplete pattern: nested user.devices without fetching devices.
    if (
        "device" in requirements
        and ("user.devices" in blob or "users.devices" in blob)
        and "/api/devices" not in blob.lower()
    ):
        feedback.append(
            "Frontend reads user.devices but never fetches /api/devices. "
            "Fetch devices from the API and filter by user_id for each user."
        )

    return feedback


def _files_for_semantic_review(
    candidate: Path,
    *,
    current_task: dict[str, Any],
    changed: list[str],
) -> dict[str, str]:
    """Load expected task files and changed files for LLM validation.

    Args:
        candidate: Absolute candidate workspace directory.
        current_task: Active dispatcher task payload.
        changed: Paths the coder created or modified this attempt.

    Returns:
        Mapping of relative path → file text for semantic review.
    """
    contents: dict[str, str] = {}
    ordered: list[str] = []
    seen: set[str] = set()
    for path in _expected_task_files(current_task) + changed:
        if path in seen:
            continue
        seen.add(path)
        ordered.append(path)
    for path in ordered:
        content = _read_candidate_file(candidate, path)
        if content is not None:
            contents[path] = content
    return contents


def _strip_check_feedback(description: str) -> str:
    """Remove dispatcher retry feedback from a task description.

    Args:
        description: Task description that may include a CHECK FEEDBACK block.

    Returns:
        Original task description without retry feedback noise.
    """
    text = str(description or "")
    if _CHECK_FEEDBACK_MARKER in text:
        return text.split(_CHECK_FEEDBACK_MARKER, 1)[0].rstrip()
    # Older retries appended unlabeled feedback blocks; keep only the
    # first paragraph group when the marker is absent but feedback was
    # prepended as a trailing "Task validation failed" section.
    marker = "\n\nTask validation failed."
    if marker in text:
        return text.split(marker, 1)[0].rstrip()
    return text.strip()


def _normalize_code_blob(file_contents: dict[str, str]) -> str:
    """Join file contents into a lowercase searchable blob."""
    return "\n".join(file_contents.values()).lower()


def feedback_claim_contradicted_by_files(
    claim: str,
    file_contents: dict[str, str],
) -> bool:
    """Return True when files already contain evidence for a 'missing' claim.

    Used to override obvious LLM false negatives (e.g. claiming device
    update is missing while ``updateDevice`` + ``PUT /api/devices`` exist).

    Args:
        claim: Validation feedback string.
        file_contents: Relative path → file text mapping under review.

    Returns:
        True when the claim asserts absence but the files show the behavior.
    """
    text = str(claim or "").strip().lower()
    if not text or not file_contents:
        return False
    absence_markers = (
        "missing",
        "not present",
        "no functionality",
        "does not implement",
        "doesn't implement",
        "not implemented",
        "absent",
        "lack",
        "without",
    )
    if not any(marker in text for marker in absence_markers):
        return False

    blob = _normalize_code_blob(file_contents)
    compact = (
        blob.replace("_", "")
        .replace("-", "")
        .replace(" ", "")
        .replace("'", "")
        .replace('"', "")
    )

    mentions_update = "update" in text or "edit" in text or "put" in text
    mentions_create = "create" in text or "add" in text or "post" in text
    mentions_delete = "delete" in text or "remove" in text
    mentions_device = "device" in text
    mentions_user = "user" in text and "device" not in text

    if mentions_update and mentions_device:
        has_handler = any(
            token in compact
            for token in ("updatedevice", "editdevice", "submitdeviceedit")
        )
        has_put = "put" in blob and "/api/devices" in blob
        return has_handler and has_put

    if mentions_update and mentions_user:
        has_handler = any(
            token in compact for token in ("updateuser", "edituser", "submituseredit")
        )
        has_put = "put" in blob and "/api/users" in blob
        return has_handler and has_put

    if mentions_create and mentions_device:
        has_handler = any(
            token in compact for token in ("createdevice", "adddevice", "submitdevice")
        )
        has_post = "post" in blob and "/api/devices" in blob
        return has_handler and has_post

    if mentions_create and mentions_user:
        has_handler = any(
            token in compact for token in ("createuser", "adduser", "submituser")
        )
        has_post = "post" in blob and "/api/users" in blob
        return has_handler and has_post

    if mentions_delete and mentions_device:
        has_handler = "deletedevice" in compact or "removedevice" in compact
        has_delete = "delete" in blob and "/api/devices" in blob
        return has_handler and has_delete

    if mentions_delete and mentions_user:
        has_handler = "deleteuser" in compact or "removeuser" in compact
        has_delete = "delete" in blob and "/api/users" in blob
        return has_handler and has_delete

    return False


def filter_actionable_validation_feedback(
    feedback: list[str],
    file_contents: dict[str, str],
) -> list[str]:
    """Drop feedback items contradicted by clear on-disk evidence.

    Args:
        feedback: Raw LLM validation feedback strings.
        file_contents: Files reviewed for this task.

    Returns:
        Feedback items that still appear actionable.
    """
    kept: list[str] = []
    for item in feedback:
        text = str(item).strip()
        if not text:
            continue
        if feedback_claim_contradicted_by_files(text, file_contents):
            logger.info(
                "Ignoring contradicted validation claim: %s",
                text,
            )
            continue
        kept.append(text)
    return kept


def _build_llm_prompt(
    *,
    current_task: dict[str, Any],
    coder_result: dict[str, Any],
    file_contents: dict[str, str],
) -> str:
    """Build the human prompt for semantic task validation.

    Args:
        current_task: Active dispatcher task payload.
        coder_result: Latest coder result dictionary.
        file_contents: Mapping of relative path → file text.

    Returns:
        Prompt string for the validation model.
    """
    task_id = str(current_task.get("id") or "full_plan")
    title = str(current_task.get("title") or "").strip() or "(untitled task)"
    description = _strip_check_feedback(
        str(current_task.get("description") or "").strip() or "(no description)"
    )
    criteria = [
        str(item)
        for item in (current_task.get("acceptance_criteria") or [])
        if str(item)
    ]
    expected = _expected_task_files(current_task)
    created = [_normalize(str(p)) for p in (coder_result.get("created_files") or [])]
    modified = [_normalize(str(p)) for p in (coder_result.get("modified_files") or [])]
    summary = str(coder_result.get("summary") or "").strip()

    criteria_block = (
        "\n".join(f"- [{index}] {text}" for index, text in enumerate(criteria))
        if criteria
        else "- (none provided)"
    )
    files_block_parts: list[str] = []
    for path, content in list(file_contents.items())[:_MAX_FILES_FOR_PROMPT]:
        clipped = content[:_MAX_FILE_CHARS_FOR_PROMPT]
        if len(content) > _MAX_FILE_CHARS_FOR_PROMPT:
            clipped += "\n... [truncated]"
        files_block_parts.append(f"### {path}\n```\n{clipped}\n```")
    files_block = (
        "\n\n".join(files_block_parts) if files_block_parts else "(no file contents)"
    )

    return (
        f"Task id: {task_id}\n"
        f"Title: {title}\n"
        f"Description:\n{description}\n\n"
        f"Expected files: {', '.join(expected) if expected else '(none declared)'}\n"
        f"Created files: {', '.join(created) if created else '(none)'}\n"
        f"Modified files: {', '.join(modified) if modified else '(none)'}\n"
        f"Coder summary: {summary or '(none)'}\n\n"
        f"Acceptance criteria:\n{criteria_block}\n\n"
        f"File contents:\n{files_block}\n\n"
        "Return a ValidationReport deciding whether this task is complete. "
        "Use JSON booleans true/false for passed and every criteria_results "
        "value (never strings like 'pass' or 'fail'). "
        "If the files already contain clear evidence for a criterion, mark "
        "it passed=true and do not claim that behavior is missing."
    )


def _run_llm_validation(
    model: ValidationModel,
    *,
    current_task: dict[str, Any],
    coder_result: dict[str, Any],
    file_contents: dict[str, str],
) -> ValidationReport:
    """Ask the model whether the changed files complete the task.

    Args:
        model: Chat model supporting structured output.
        current_task: Active dispatcher task payload.
        coder_result: Latest coder result dictionary.
        file_contents: Mapping of relative path → file text.

    Returns:
        Parsed validation report.

    Raises:
        ValueError: If the model returns an unsupported payload.
        Exception: Propagates model invocation failures.
    """
    # function_calling avoids Azure/OpenAI strict json_schema limits
    # (dict[str, bool] / optional fields are rejected by response_format).
    structured = model.with_structured_output(
        ValidationReport, method="function_calling"
    )
    prompt = _build_llm_prompt(
        current_task=current_task,
        coder_result=coder_result,
        file_contents=file_contents,
    )
    result = structured.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )
    if isinstance(result, ValidationReport):
        return result
    if isinstance(result, dict):
        return ValidationReport.model_validate(result)
    raise ValueError(f"unsupported validation model payload: {type(result)!r}")


def validation_node(
    state: WorkflowState,
    *,
    model: ValidationModel | None = None,
    skip_llm: bool = False,
) -> dict[str, Any]:
    """Validate that coder file changes complete the current task.

    Runs deterministic file-presence and stub checks first. When those
    pass, optionally asks an LLM to compare file contents against the
    task description and acceptance criteria. Missing Azure configuration
    falls back to the deterministic result so local graph tests can run
    without live model calls.

    Args:
        state: Shared workflow state after a successful syntax check.
        model: Optional injectable validation model (tests / overrides).
        skip_llm: When ``True``, skip semantic LLM evaluation.

    Returns:
        Partial state update with ``validation_passed``,
        ``validation_feedback``, and a routing ``status``. Does not
        select the next graph node.
    """
    workspace_path = state.get("workspace_path")
    if not workspace_path:
        feedback = ["workspace_path is required before task validation"]
        return {
            "validation_passed": False,
            "validation_feedback": feedback,
            "status": "validation_failed",
            "errors": [{"type": "validation_failed", "message": feedback[0]}],
        }

    candidate = candidate_dir(workspace_path)
    if not candidate.is_dir():
        feedback = [f"candidate workspace missing: {candidate}"]
        return {
            "validation_passed": False,
            "validation_feedback": feedback,
            "status": "validation_failed",
            "errors": [{"type": "validation_failed", "message": feedback[0]}],
        }

    current_task = dict(state.get("current_task") or {})
    coder_result = dict(state.get("coder_result") or {})
    changed = _task_changed_files(coder_result)
    if not changed:
        # Tolerate incomplete coder_result payloads by falling back to the
        # cumulative generated_files list when present on disk.
        fallback: list[str] = []
        seen: set[str] = set()
        for raw in state.get("generated_files") or []:
            path = _normalize(str(raw))
            if not path or path in seen:
                continue
            seen.add(path)
            fallback.append(path)
        if fallback:
            coder_result = {
                **coder_result,
                "created_files": fallback,
                "modified_files": list(coder_result.get("modified_files") or []),
            }
            changed = fallback

    deterministic = collect_deterministic_validation_feedback(
        candidate,
        current_task=current_task,
        coder_result=coder_result,
    )
    if deterministic:
        logger.warning(
            "validation failed (deterministic): %s",
            "; ".join(deterministic[:5]),
        )
        return {
            "validation_passed": False,
            "validation_feedback": deterministic,
            "status": "validation_failed",
            "errors": [
                {
                    "type": "validation_failed",
                    "message": "; ".join(deterministic[:5]),
                }
            ],
        }

    file_contents = _files_for_semantic_review(
        candidate,
        current_task=current_task,
        changed=changed,
    )

    if skip_llm:
        return {
            "validation_passed": True,
            "validation_feedback": [],
            "status": "validation_ok",
            "errors": [],
        }

    active_model = model
    if active_model is None:
        try:
            active_model = create_validation_llm()
        except Exception as exc:  # noqa: BLE001 - fall back without live LLM
            logger.info(
                "Validation LLM unavailable (%s); accepting deterministic pass",
                exc,
            )
            return {
                "validation_passed": True,
                "validation_feedback": [],
                "status": "validation_ok",
                "errors": [],
            }

    try:
        report = _run_llm_validation(
            active_model,
            current_task=current_task,
            coder_result=coder_result,
            file_contents=file_contents,
        )
    except Exception as exc:  # noqa: BLE001 - treat model failure as validation fail
        logger.exception("Task validation model failed")
        feedback = [
            f"Task validation model failed ({exc}). Re-implement the task "
            "so the created/modified files clearly match the description."
        ]
        return {
            "validation_passed": False,
            "validation_feedback": feedback,
            "status": "validation_failed",
            "errors": [{"type": "validation_failed", "message": str(exc)}],
        }

    if report.passed:
        return {
            "validation_passed": True,
            "validation_feedback": [],
            "status": "validation_ok",
            "errors": [],
        }

    feedback = [item.strip() for item in report.feedback if item and str(item).strip()]
    if not feedback:
        feedback = [
            report.summary.strip()
            or "Task validation failed: created/modified files do not "
            "satisfy the task description."
        ]
    actionable = filter_actionable_validation_feedback(feedback, file_contents)
    if not actionable:
        logger.warning(
            "validation LLM failed but all claims were contradicted by file "
            "evidence; accepting pass. original=%s",
            "; ".join(feedback[:5]),
        )
        return {
            "validation_passed": True,
            "validation_feedback": [],
            "status": "validation_ok",
            "errors": [],
        }

    logger.warning(
        "validation failed (llm): %s",
        "; ".join(actionable[:5]),
    )
    return {
        "validation_passed": False,
        "validation_feedback": actionable,
        "status": "validation_failed",
        "errors": [
            {
                "type": "validation_failed",
                "message": "; ".join(actionable[:5]),
            }
        ],
    }


__all__ = [
    "collect_crud_requirement_feedback",
    "collect_deterministic_validation_feedback",
    "create_validation_llm",
    "feedback_claim_contradicted_by_files",
    "filter_actionable_validation_feedback",
    "validation_node",
]
