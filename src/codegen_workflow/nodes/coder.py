"""Coder agent node for materializing a project plan as files.

Runs a bounded model–tool loop that writes source, configuration, tests,
and documentation into the isolated ``candidate/`` workspace. Returns
paths, hashes, and a ``CoderResult`` summary rather than file contents.
"""

from __future__ import annotations

import json
import logging
import os
from collections import deque
from typing import Any, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from codegen_workflow.routing import MAX_ITERATIONS
from codegen_workflow.schemas.coder import CoderResult
from codegen_workflow.schemas.plan import (
    FileSpecification,
    ImplementationTask,
    PlanValidationError,
    ProjectPlan,
    validate_plan,
)
from codegen_workflow.state import WorkflowState
from codegen_workflow.tools.workspace import (
    DEFAULT_MAX_FILE_SIZE,
    DEFAULT_MAX_GENERATED_FILES,
    DEFAULT_MAX_PROJECT_SIZE,
    WorkspaceFileTools,
    WorkspaceLimitError,
    WorkspaceSecurityError,
)
from codegen_workflow.workspace import candidate_dir

logger = logging.getLogger(__name__)

DEFAULT_CODER_MODEL = os.environ.get("CODER_MODEL", "gpt-4o-mini")

MAX_TOOL_CALLS_PER_ITERATION = 80
MAX_MODEL_RETRIES = 3
MAX_CODER_ITERATIONS = MAX_ITERATIONS
_MAX_PATCH_CONTEXT_CHARS = 8_000
_MAX_PATCH_CONTEXT_FILES = 6

SYSTEM_PROMPT = """\
You are the coder for a greenfield code-generation workflow.
There is no existing repository outside the provided workspace.
Use only the provided tools to inspect and modify files.

The dispatcher assigns exactly one implementation task per invocation.
When a Current task section is present, implement ONLY that task.
Do not implement other plan tasks, and do not expand scope beyond the
task files and acceptance criteria except where the task itself requires
cross-file wiring (integration) or documentation. Use the plan summary
for language, framework, architecture, dependency, and run-command
context.

Rules:
- The assigned task is authoritative for this invocation.
- The planner plan is authoritative for project-wide choices.
- Do not silently redesign architecture or invent unrelated files.
- All paths are relative to the project root (candidate workspace).
- Generate complete, runnable files for the assigned task. No TODO stubs
  for required behavior.
- No ellipses standing in for implementation.
- No hardcoded credentials; use environment variables for secrets.
- Never write forbidden secret files (.env, credentials.json, etc.).
- Include meaningful error handling in the files you touch.
- Keep imports and interfaces consistent with existing workspace files.
- Prefer the language and framework selected in the plan.
- Do not add dependencies absent from the plan unless essential; if you
  must, record the reason via unresolved issues in your final summary.

## Integration tasks

When the Current task is an integration task (title/description mentions
integration/wiring, or acceptance criteria require serving UI from the
server):
1. Read the existing backend entrypoint and frontend assets first.
2. Wire the full app so it runs with the plan run_command.
3. Ensure the server serves the UI entry page (for example GET ``/``
   returns index.html) and serves referenced static assets
   (script.js, styles.css, etc.).
4. Align frontend fetch/XHR/API paths with real backend routes.
5. Create any missing asset referenced by the HTML that is in the task
   files or required for the acceptance criteria (for example styles.css).
6. Do not leave the UI as orphaned files that the server never serves.

## Documentation tasks

When the Current task has task_type ``documentation`` (or creates
README.md):
1. Write a complete README.md (not a stub).
2. Include at least these sections: Overview, Requirements, Install,
   Run, and Validate (when validation_commands exist).
3. Use the plan's install_commands, run_command, validation_commands,
   language, framework, and dependencies — do not invent incompatible
   instructions.
4. Document how the wired app is started and which URLs/endpoints matter
   for UI+API projects.

Process:
1. Inspect the workspace with list_files / read_file.
2. Read the Current task section and implement only its files and
   acceptance criteria (plus required integration wiring described above).
3. When no Current task is provided (full-plan fallback), create or
   revise files from the plan file_manifest in dependency order, including
   full-app wiring and README documentation.
4. For implementation_revision, read existing files first and make
   targeted changes for the assigned task while preserving the plan.
5. For feedback_patch (check-retry), KEEP existing files. The prompt
   already includes current file contents and check feedback. Apply a
   concrete write_file fix for the named defect (different from the
   previous failed attempt). Prefer minimal edits. Only create a missing
   required task file.
6. For plan_revision, reconcile only the assigned task files with the
   revised plan unless no task is assigned, in which case reconcile the
   full manifest.
7. Address reviewer findings and human feedback only when they affect
   the assigned task files.
8. Call resolve_feedback(finding_id, resolution) only after making the
   corresponding file changes.
9. When finished, stop calling tools and reply with a short plain-text
   summary of what you did for this task.
"""


def select_coder_mode(state: WorkflowState, existing_files: list[str]) -> str:
    """Select the coder operating mode for this attempt.

    Args:
        state: Current workflow state.
        existing_files: Relative paths already present under candidate/.

    Returns:
        One of ``initial_generation``, ``implementation_revision``,
        ``plan_revision``, or ``feedback_patch``.
    """
    if int(state.get("check_retry_count") or 0) > 0:
        return "feedback_patch" if existing_files else "initial_generation"
    if not existing_files:
        return "initial_generation"
    if state.get("previous_plan") and state.get("plan_diff"):
        return "plan_revision"
    return "implementation_revision"


def _normalize_path(path: str) -> str:
    """Normalize a relative path to posix form without a leading ``./``."""
    return path.replace("\\", "/").lstrip("./")


def collect_patch_targets(
    *,
    current_task: dict[str, Any] | ImplementationTask | None,
    coder_result: dict[str, Any] | None,
    existing_files: list[str],
) -> list[str]:
    """Decide which relative paths should be patched on a check retry.

    Prefers the dispatcher task ``files`` list. Falls back to files the
    previous coder attempt claimed to create or modify when they still
    exist on disk.

    Args:
        current_task: Active dispatcher task payload.
        coder_result: Latest coder result, if any.
        existing_files: Relative paths currently in the candidate tree.

    Returns:
        Ordered unique relative paths to patch.
    """
    existing = {_normalize_path(path) for path in existing_files}
    task = _normalize_task(current_task)
    targets: list[str] = []
    seen: set[str] = set()

    if task is not None:
        for raw in task.files:
            path = _normalize_path(str(raw))
            if path and path not in seen:
                seen.add(path)
                targets.append(path)

    if not targets and isinstance(coder_result, dict):
        for key in ("created_files", "modified_files"):
            for raw in coder_result.get(key) or []:
                path = _normalize_path(str(raw))
                if path and path in existing and path not in seen:
                    seen.add(path)
                    targets.append(path)

    return targets


def collect_check_feedback(state: WorkflowState) -> list[str]:
    """Collect syntax/validation/integration feedback for check retries.

    Args:
        state: Current workflow state.

    Returns:
        Ordered unique non-empty feedback strings.
    """
    seen: set[str] = set()
    items: list[str] = []
    for key in ("syntax_feedback", "validation_feedback", "integration_feedback"):
        for raw in state.get(key) or []:
            text = str(raw).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            items.append(text)
    return items


def load_patch_file_contents(
    tools: WorkspaceFileTools,
    targets: list[str],
    *,
    max_files: int = _MAX_PATCH_CONTEXT_FILES,
    max_chars: int = _MAX_PATCH_CONTEXT_CHARS,
) -> dict[str, str]:
    """Load current on-disk contents for feedback-patch targets.

    Args:
        tools: Workspace toolkit scoped to the candidate root.
        targets: Relative paths to include.
        max_files: Maximum number of files to embed.
        max_chars: Per-file character budget before truncation.

    Returns:
        Mapping of relative path → file text for prompt context.
    """
    contents: dict[str, str] = {}
    for path in targets[:max_files]:
        normalized = _normalize_path(path)
        if not normalized:
            continue
        try:
            text = tools.read_file(normalized)
        except Exception:  # noqa: BLE001 - missing/unreadable files are omitted
            continue
        if len(text) > max_chars:
            text = text[:max_chars] + "\n... [truncated]"
        contents[normalized] = text
    return contents


class ToolCallingModel(Protocol):
    """Minimal protocol for a tool-calling chat model."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        """Bind tools for subsequent invoke calls."""

    def invoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
        """Invoke the model."""


class CoderLimitError(RuntimeError):
    """Raised when a configured coder execution limit is exceeded."""


def create_coder_llm(
    *,
    model_name: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Create the default AzureChatOpenAI model used by the coder.

    Args:
        model_name: Optional Azure deployment name.
        temperature: Sampling temperature (prefer low for codegen).

    Returns:
        A chat model instance that supports ``bind_tools``.
    """
    from codegen_workflow.llm import create_azure_chat_model

    return create_azure_chat_model(
        model_name=model_name or DEFAULT_CODER_MODEL,
        temperature=temperature,
    )


def topological_file_order(manifest: list[FileSpecification]) -> list[str]:
    """Order manifest paths so dependencies come before dependents.

    Args:
        manifest: Planner file specifications.

    Returns:
        Ordered relative paths. Cycles fall back to declaration order
        for remaining nodes.
    """
    paths = [spec.path.replace("\\", "/") for spec in manifest]
    path_set = set(paths)
    dependents: dict[str, list[str]] = {path: [] for path in paths}
    indegree: dict[str, int] = {path: 0 for path in paths}

    for spec in manifest:
        path = spec.path.replace("\\", "/")
        for dep in spec.depends_on:
            dep_norm = dep.replace("\\", "/")
            if dep_norm in path_set:
                dependents[dep_norm].append(path)
                indegree[path] += 1

    queue = deque(sorted(path for path, degree in indegree.items() if degree == 0))
    ordered: list[str] = []
    while queue:
        node = queue.popleft()
        ordered.append(node)
        for child in sorted(dependents[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    if len(ordered) < len(paths):
        remaining = [path for path in paths if path not in set(ordered)]
        ordered.extend(remaining)
    return ordered


def extract_findings(state: WorkflowState) -> list[tuple[str, str]]:
    """Collect stable finding ids and messages from workflow state.

    Args:
        state: Current workflow state.

    Returns:
        Ordered ``(finding_id, description)`` pairs.
    """
    findings: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(finding_id: str, description: str) -> None:
        fid = finding_id.strip()
        if not fid or fid in seen:
            return
        seen.add(fid)
        findings.append((fid, description.strip()))

    for index, item in enumerate(state.get("feedback_history") or []):
        if not isinstance(item, dict):
            continue
        decision = str(item.get("decision") or "")
        feedback = str(item.get("feedback") or "").strip()
        if decision != "request_changes" and not feedback:
            continue
        if not feedback and decision != "request_changes":
            continue
        gate = str(item.get("gate") or "human")
        iteration = item.get("iteration", index)
        finding_id = str(
            item.get("id") or item.get("finding_id") or f"{gate}_{iteration}_{index}"
        )
        text = feedback or f"{gate} requested changes"
        add(finding_id, text)

    review = state.get("review_report") or {}
    raw_findings = review.get("findings") or []
    if isinstance(raw_findings, list):
        for index, finding in enumerate(raw_findings):
            if isinstance(finding, dict):
                finding_id = str(
                    finding.get("id") or finding.get("finding_id") or f"review_{index}"
                )
                description = str(
                    finding.get("description")
                    or finding.get("message")
                    or finding.get("summary")
                    or finding
                )
                add(finding_id, description)
            else:
                add(f"review_{index}", str(finding))

    for index, item in enumerate(state.get("syntax_feedback") or []):
        text = str(item).strip()
        if text:
            add(f"syntax_{index}", text)

    for index, item in enumerate(state.get("validation_feedback") or []):
        text = str(item).strip()
        if text:
            add(f"validation_{index}", text)

    for index, item in enumerate(state.get("integration_feedback") or []):
        text = str(item).strip()
        if text:
            add(f"integration_{index}", text)

    return findings


def _normalize_task(
    current_task: dict[str, Any] | ImplementationTask | None,
) -> ImplementationTask | None:
    """Parse an optional dispatcher task payload.

    Args:
        current_task: Raw task dict from state, model instance, or None.

    Returns:
        Validated task, or ``None`` when absent/invalid.
    """
    if current_task is None:
        return None
    if isinstance(current_task, ImplementationTask):
        return current_task
    if not isinstance(current_task, dict) or not current_task:
        return None
    try:
        return ImplementationTask.model_validate(current_task)
    except (ValidationError, ValueError, TypeError):
        return None


def _is_integration_task(task: ImplementationTask) -> bool:
    """Return whether a task is an end-to-end integration/wiring task.

    Args:
        task: Dispatcher-assigned implementation task.

    Returns:
        True when title, description, or acceptance criteria indicate
        frontend/backend wiring responsibilities.
    """
    haystack = " ".join(
        [
            task.title,
            task.description,
            " ".join(task.acceptance_criteria),
            task.task_type,
        ]
    ).lower()
    markers = (
        "integrat",
        "wiring",
        "wire the",
        "end-to-end",
        "end to end",
        "serve the ui",
        "serve index",
        "static asset",
        "full app",
    )
    return any(marker in haystack for marker in markers)


def _is_documentation_task(task: ImplementationTask) -> bool:
    """Return whether a task is a documentation/README task.

    Args:
        task: Dispatcher-assigned implementation task.

    Returns:
        True when the task type or files indicate documentation work.
    """
    if task.task_type == "documentation":
        return True
    normalized = {path.replace("\\", "/").lower() for path in task.files}
    if any(path == "readme.md" or path.endswith("/readme.md") for path in normalized):
        return True
    haystack = f"{task.title} {task.description}".lower()
    return "readme" in haystack or "documentation" in haystack


def _manifest_for_task(
    plan: ProjectPlan,
    task: ImplementationTask | None,
) -> list[FileSpecification]:
    """Select manifest entries relevant to the assigned task.

    Args:
        plan: Validated project plan.
        task: Dispatcher-assigned task, if any.

    Returns:
        Task-scoped manifest entries, or the full manifest when no task
        files are declared. Integration tasks also include likely UI and
        server entry files from the plan manifest.
    """
    if task is None or not task.files:
        return list(plan.file_manifest)
    wanted = {path.replace("\\", "/") for path in task.files}
    if _is_integration_task(task):
        for spec in plan.file_manifest:
            path = spec.path.replace("\\", "/")
            lower = path.lower()
            if (
                lower.endswith(
                    (
                        "index.html",
                        "script.js",
                        "styles.css",
                        "style.css",
                        "app.py",
                        "main.py",
                        "server.js",
                        "server.ts",
                    )
                )
                or lower.endswith("/app.py")
                or lower.endswith("/main.py")
            ):
                wanted.add(path)
    scoped = [
        spec
        for spec in plan.file_manifest
        if spec.path.replace("\\", "/") in wanted
    ]
    return scoped or list(plan.file_manifest)


def _is_frontend_task(task: ImplementationTask) -> bool:
    """Return whether a task primarily implements frontend UI behavior.

    Args:
        task: Dispatcher-assigned implementation task.

    Returns:
        True when files/title/description indicate HTML/JS UI work.
    """
    normalized = {path.replace("\\", "/").lower() for path in task.files}
    if any(
        path.endswith((".html", ".js", ".css")) or path in {"script.js", "styles.css"}
        for path in normalized
    ):
        return True
    haystack = f"{task.title} {task.description}".lower()
    return any(
        marker in haystack
        for marker in ("frontend", "landing page", "ui ", "user interface")
    )


def _task_guidance_section(task: ImplementationTask) -> str | None:
    """Build extra prompt guidance for integration or documentation tasks.

    Args:
        task: Dispatcher-assigned implementation task.

    Returns:
        Guidance markdown section, or ``None`` when not applicable.
    """
    if _is_integration_task(task):
        return (
            "## Integration guidance\n"
            "This is a full-app integration task.\n"
            "Read existing backend and frontend files before editing.\n"
            "Wire the server so it serves the UI entry page and static "
            "assets, and ensure frontend API calls match backend routes.\n"
            "After wiring, the plan run_command must start a usable app "
            "(not disconnected orphan HTML/JS files)."
        )
    if _is_documentation_task(task):
        return (
            "## Documentation guidance\n"
            "Write a complete README.md with these sections:\n"
            "1. Overview\n"
            "2. Requirements\n"
            "3. Install (use plan install_commands)\n"
            "4. Run (use plan run_command)\n"
            "5. Validate (use plan validation_commands when present)\n"
            "Describe the real wired application, not placeholders."
        )
    if _is_frontend_task(task):
        return (
            "## Frontend guidance\n"
            "Implement the FULL UI required by the acceptance criteria.\n"
            "If criteria mention create/update/delete for users and/or "
            "devices, include working forms/controls and matching fetch "
            "calls for EVERY mentioned operation.\n"
            "Fetch users from /api/users and devices from /api/devices, "
            "then filter devices by user_id. Do not assume nested "
            "user.devices unless the API actually returns that shape.\n"
            "Prefer relative API paths (/api/...) when the backend serves "
            "the UI from the same origin.\n"
            "After each mutation, refresh the visible lists from the API."
        )
    return None


def build_coder_prompt(
    *,
    user_request: str,
    plan: ProjectPlan,
    iteration: int,
    existing_files: list[str],
    findings: list[tuple[str, str]],
    mode: str | None = None,
    plan_diff: dict[str, Any] | None = None,
    current_task: dict[str, Any] | ImplementationTask | None = None,
    check_retry_count: int = 0,
    patch_targets: list[str] | None = None,
    check_feedback: list[str] | None = None,
    patch_file_contents: dict[str, str] | None = None,
) -> str:
    """Build the human prompt for one coder invocation.

    Args:
        user_request: Original software requirement.
        plan: Validated project plan.
        iteration: Current iteration count before this coder run.
        existing_files: Relative paths already present in the workspace.
        findings: Extracted findings to address.
        mode: Optional explicit coder mode.
        plan_diff: Optional manifest diff for plan-revision mode.
        current_task: Task assigned by the dispatcher for this call.
        check_retry_count: Active-task check retry counter from the
            dispatcher (``0`` on the first attempt).
        patch_targets: Paths that should be patched on a check retry.
        check_feedback: Syntax/validation/integration feedback strings.
        patch_file_contents: Current on-disk contents for patch targets.

    Returns:
        Prompt text for the tool-calling model.
    """
    resolved_mode = mode or (
        "implementation_revision" if existing_files else "initial_generation"
    )
    task = _normalize_task(current_task)
    scoped_manifest = _manifest_for_task(plan, task)
    ordered = topological_file_order(scoped_manifest)
    findings_block = (
        "\n".join(f"- {fid}: {desc}" for fid, desc in findings) if findings else "None."
    )
    manifest_lines = []
    for spec in scoped_manifest:
        manifest_lines.append(
            f"- {spec.path} [{spec.file_type}] depends_on={spec.depends_on}: "
            f"{spec.purpose}"
        )
    targets = [
        _normalize_path(path)
        for path in (patch_targets or [])
        if _normalize_path(path)
    ]
    feedback_items = [
        str(item).strip() for item in (check_feedback or []) if str(item).strip()
    ]

    sections = [
        f"## Mode\n{resolved_mode} (current iteration={iteration}, "
        f"check_retry_count={check_retry_count})",
        f"## User request\n{user_request.strip()}",
        "## Plan summary\n"
        f"project_name={plan.project_name}\n"
        f"language={plan.language}\n"
        f"framework={plan.framework}\n"
        f"architecture_pattern={plan.architecture_pattern}\n"
        f"dependencies={plan.dependencies}\n"
        f"install_commands={plan.install_commands}\n"
        f"validation_commands={plan.validation_commands}\n"
        f"run_command={plan.run_command}",
    ]

    if task is not None:
        criteria = "\n".join(f"- {item}" for item in task.acceptance_criteria)
        files = "\n".join(f"- {path}" for path in task.files) if task.files else "- None."
        sections.append(
            "## Current task\n"
            "Implement ONLY this dispatcher-assigned task. Do not perform "
            "other plan tasks in this invocation.\n\n"
            f"id={task.id}\n"
            f"story_id={task.story_id}\n"
            f"title={task.title}\n"
            f"task_type={task.task_type}\n"
            f"dependencies={task.dependencies}\n"
            f"description={task.description}\n\n"
            f"Task files:\n{files}\n\n"
            f"Acceptance criteria:\n{criteria}"
        )
        guidance = _task_guidance_section(task)
        if guidance:
            sections.append(guidance)
    else:
        sections.append(
            "## Current task\n"
            "None. Full-plan fallback: implement the scoped file manifest "
            "for this invocation, including full-app wiring and README "
            "documentation when the plan requires them."
        )

    sections.extend(
        [
            "## Recommended generation order\n"
            + ("\n".join(f"- {p}" for p in ordered) if ordered else "- None."),
            "## File manifest (in scope)\n"
            + ("\n".join(manifest_lines) if manifest_lines else "- None."),
            "## Existing workspace files\n"
            + (
                "\n".join(f"- {p}" for p in existing_files)
                if existing_files
                else "None."
            ),
            "## Findings to address\n" + findings_block,
        ]
    )

    if resolved_mode == "feedback_patch" or check_retry_count > 0:
        target_lines = (
            "\n".join(f"- {path}" for path in targets)
            if targets
            else "- (all task files)"
        )
        feedback_lines = (
            "\n".join(f"- {item}" for item in feedback_items)
            if feedback_items
            else "- (see Current task description / acceptance criteria)"
        )
        file_blocks: list[str] = []
        for path, content in (patch_file_contents or {}).items():
            file_blocks.append(f"### {path}\n```\n{content}\n```")
        files_block = (
            "\n\n".join(file_blocks)
            if file_blocks
            else "(no on-disk patch targets loaded; create missing files)"
        )
        sections.append(
            "## Feedback patch (check retry)\n"
            f"check_retry_count={check_retry_count}. A previous attempt for "
            "this task failed syntax, validation, or integration checks.\n"
            "The previous patch did NOT resolve the feedback below — do not "
            "repeat the same ineffective change.\n"
            "Do NOT delete or recreate the whole task from scratch.\n"
            "You MUST:\n"
            "1. Inspect the Current patch-target file contents below.\n"
            "2. Identify the exact lines that cause the check feedback.\n"
            "3. Apply a targeted write_file that fixes that defect while "
            "preserving working behavior.\n"
            "4. For UI id/form bugs, prefer an explicit hidden input or "
            "variable that is set on Edit click and read on Submit "
            "(do not rely on an empty data-user-id=\"\" placeholder alone).\n"
            "5. Create a patch-target file only when it is missing.\n"
            "6. Do not finish without changing at least one file that "
            "addresses the feedback.\n\n"
            f"Patch targets:\n{target_lines}\n\n"
            f"Check feedback to fix:\n{feedback_lines}\n\n"
            f"Current patch-target file contents:\n{files_block}"
        )

    if resolved_mode == "plan_revision":
        diff = plan_diff or {}
        added = list(diff.get("added") or [])
        removed = list(diff.get("removed") or [])
        retained = list(diff.get("retained") or [])
        if task is not None and task.files:
            wanted = {path.replace("\\", "/") for path in task.files}
            added = [path for path in added if path.replace("\\", "/") in wanted]
            removed = [path for path in removed if path.replace("\\", "/") in wanted]
            retained = [path for path in retained if path.replace("\\", "/") in wanted]
        sections.extend(
            [
                "## Plan revision\n"
                "The project plan has been revised.\n\n"
                "The revised plan is authoritative.\n\n"
                + (
                    "Reconcile only the Current task files with the revised plan.\n"
                    if task is not None
                    else "Reconcile the complete workspace with the revised plan.\n"
                )
                + "\n"
                "Files added to the in-scope manifest must be created.\n"
                "Files removed from the in-scope manifest must be deleted.\n"
                "Retained files must be updated when affected by the "
                "requested feature change.\n\n"
                "Do not preserve obsolete files from the previous plan "
                "unless the revised plan explicitly requires them.",
                "## Manifest changes\n"
                "Added files:\n"
                + ("\n".join(f"- {path}" for path in added) if added else "- None.")
                + "\n\nRemoved files:\n"
                + (
                    "\n".join(f"- {path}" for path in removed)
                    if removed
                    else "- None."
                )
                + "\n\nRetained files:\n"
                + (
                    "\n".join(f"- {path}" for path in retained)
                    if retained
                    else "- None."
                ),
            ]
        )
    elif resolved_mode == "implementation_revision":
        sections.append(
            "## Implementation revision\n"
            "Preserve the active plan. Read existing files first and make "
            "targeted changes for the Current task (and applicable findings) "
            "without redesigning the project structure."
        )

    if resolved_mode == "feedback_patch" or check_retry_count > 0:
        sections.append(
            "Use tools to write_file the fixed patch targets now (file "
            "contents are already provided above), then stop with a short "
            "summary of the exact defect you fixed."
        )
    else:
        sections.append(
            "Use tools to implement only the Current task files, then stop with "
            "a short summary of this task."
        )
    return "\n\n".join(sections)


def run_tool_loop(
    llm: Any,
    tools: WorkspaceFileTools,
    messages: list[Any],
    *,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_ITERATION,
    max_model_retries: int = MAX_MODEL_RETRIES,
) -> tuple[list[Any], int, str]:
    """Execute a bounded model–tool loop.

    Args:
        llm: Chat model supporting ``bind_tools`` / ``invoke``.
        tools: Workspace toolkit used to execute tool calls.
        messages: Conversation messages seeded with system/human prompts.
        max_tool_calls: Hard cap on tool invocations this iteration.
        max_model_retries: Retries for transient model invoke failures.

    Returns:
        Tuple of ``(messages, tool_call_count, final_text_summary)``.

    Raises:
        CoderLimitError: When the tool-call budget is exhausted.
        Exception: Propagates non-retryable model errors.
    """
    langchain_tools = tools.as_langchain_tools()
    bound = llm.bind_tools(langchain_tools)
    tool_call_count = 0
    final_text = ""

    while True:
        response: Any | None = None
        last_error: Exception | None = None
        for _attempt in range(1, max_model_retries + 1):
            try:
                response = bound.invoke(messages)
                break
            except TimeoutError:
                raise
            except Exception as exc:  # noqa: BLE001 - bounded retry wrapper
                last_error = exc
                logger.warning("coder model invoke failed: %s", exc)
                continue
        if response is None:
            assert last_error is not None
            raise last_error

        messages.append(response)
        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            content = getattr(response, "content", "") or ""
            if isinstance(content, list):
                parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text") or ""))
                    else:
                        parts.append(str(block))
                final_text = "\n".join(parts).strip()
            else:
                final_text = str(content).strip()
            break

        for call in tool_calls:
            if tool_call_count >= max_tool_calls:
                raise CoderLimitError(
                    f"exceeded maximum tool calls ({max_tool_calls}) for this iteration"
                )
            tool_call_count += 1
            name = (
                call.get("name")
                if isinstance(call, dict)
                else getattr(call, "name", "")
            )
            call_id = (
                call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
            ) or f"call_{tool_call_count}"
            args = (
                call.get("args")
                if isinstance(call, dict)
                else getattr(call, "args", {})
            ) or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            try:
                result_text = tools.invoke_tool(str(name), dict(args))
            except (
                WorkspaceSecurityError,
                WorkspaceLimitError,
                FileNotFoundError,
                ValueError,
                OSError,
            ) as exc:
                result_text = f"ERROR: {exc}"
            messages.append(ToolMessage(content=result_text, tool_call_id=str(call_id)))

    return messages, tool_call_count, final_text


def compute_manifest_compliance(
    tools: WorkspaceFileTools,
    plan: ProjectPlan,
    *,
    current_task: dict[str, Any] | ImplementationTask | None = None,
) -> dict[str, bool]:
    """Map in-scope planned paths to whether they exist on disk.

    Args:
        tools: Workspace toolkit bound to the candidate directory.
        plan: Validated project plan.
        current_task: Optional dispatcher task used to scope compliance.

    Returns:
        Mapping of relative path to existence boolean.
    """
    existing = set(tools.list_files())
    scoped = _manifest_for_task(plan, _normalize_task(current_task))
    return {
        spec.path.replace("\\", "/"): spec.path.replace("\\", "/") in existing
        for spec in scoped
    }


def build_coder_result(
    *,
    tools: WorkspaceFileTools,
    plan: ProjectPlan,
    findings: list[tuple[str, str]],
    summary: str,
    tool_call_count: int,
    current_task: dict[str, Any] | ImplementationTask | None = None,
) -> CoderResult:
    """Assemble the typed coder result from tools state and findings.

    Resolutions are kept only when this iteration mutated at least one
    file; otherwise proposed resolutions are demoted to unresolved issues.
    """
    compliance = compute_manifest_compliance(
        tools,
        plan,
        current_task=current_task,
    )
    missing = [path for path, present in compliance.items() if not present]
    unresolved: list[str] = []
    if missing:
        unresolved.append("missing_manifest_files: " + ", ".join(missing))

    mutated = bool(tools.created_files or tools.modified_files or tools.deleted_files)
    resolutions: dict[str, str] = {}
    if mutated:
        resolutions = dict(tools.feedback_resolutions)
    else:
        for finding_id, resolution in tools.feedback_resolutions.items():
            unresolved.append(f"unverified_resolution:{finding_id}:{resolution}")

    finding_ids = {fid for fid, _ in findings}
    for finding_id, description in findings:
        if finding_id not in resolutions:
            unresolved.append(f"unresolved:{finding_id}:{description}")

    # Drop stale resolution keys that were never requested.
    resolutions = {
        key: value
        for key, value in resolutions.items()
        if key in finding_ids or not finding_ids
    }
    if findings:
        resolutions = {
            key: value for key, value in resolutions.items() if key in finding_ids
        }

    if not summary:
        summary = (
            f"Coder completed with {tool_call_count} tool calls; "
            f"created={len(tools.created_files)} "
            f"modified={len(tools.modified_files)} "
            f"deleted={len(tools.deleted_files)}"
        )

    return CoderResult(
        summary=summary,
        created_files=list(tools.created_files),
        modified_files=list(tools.modified_files),
        deleted_files=list(tools.deleted_files),
        unresolved_issues=unresolved,
        feedback_resolutions=resolutions,
        manifest_compliance=compliance,
    )


def _failure_update(
    *,
    iteration: int,
    summary: str,
    error_type: str,
    message: str,
    tools: WorkspaceFileTools | None = None,
    plan: ProjectPlan | None = None,
    unresolved: list[str] | None = None,
) -> dict[str, Any]:
    """Build a coder_failed state update."""
    generated_files = tools.list_files() if tools is not None else []
    file_hashes = tools.file_hashes() if tools is not None else {}
    compliance = (
        compute_manifest_compliance(tools, plan) if tools is not None and plan else {}
    )
    result = CoderResult(
        summary=summary,
        created_files=list(tools.created_files) if tools else [],
        modified_files=list(tools.modified_files) if tools else [],
        deleted_files=list(tools.deleted_files) if tools else [],
        unresolved_issues=list(unresolved or [message]),
        feedback_resolutions=dict(tools.feedback_resolutions) if tools else {},
        manifest_compliance=compliance,
    )
    return {
        "generated_files": generated_files,
        "file_hashes": file_hashes,
        "coder_result": result.model_dump(),
        "iteration": iteration,
        "status": "coder_failed",
        "errors": [{"type": error_type, "message": message}],
    }


def coder_node(
    state: WorkflowState,
    *,
    llm: ToolCallingModel | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS_PER_ITERATION,
    max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    max_project_size: int = DEFAULT_MAX_PROJECT_SIZE,
    max_generated_files: int = DEFAULT_MAX_GENERATED_FILES,
    max_model_retries: int = MAX_MODEL_RETRIES,
) -> dict[str, Any]:
    """Create or revise project files for the dispatcher-assigned task.

    When ``dispatch_phase`` is ``running``, this node performs one task
    without incrementing the workflow ``iteration`` counter. The
    dispatcher increments ``iteration`` once after all tasks finish.

    Args:
        state: Workflow state after planning or a change request.
        llm: Optional injectable tool-calling model (for tests).
        max_tool_calls: Per-iteration tool-call budget.
        max_file_size: Maximum bytes per written file.
        max_project_size: Maximum total candidate size in bytes.
        max_generated_files: Maximum file count under candidate/.
        max_model_retries: Bounded retries for model invoke failures.

    Returns:
        State update with ``generated_files``, ``file_hashes``,
        ``coder_result``, ``iteration``, and ``status``.
    """
    current_iteration = int(state.get("iteration") or 0)
    dispatch_running = str(state.get("dispatch_phase") or "") == "running"
    # Dispatcher owns the attempt counter for multi-task passes.
    next_iteration = current_iteration if dispatch_running else current_iteration + 1
    max_iterations = int(state.get("max_iterations") or MAX_CODER_ITERATIONS)
    if current_iteration >= max_iterations:
        return _failure_update(
            iteration=current_iteration,
            summary="coder iteration limit reached",
            error_type="iteration_limit",
            message=(
                f"iteration {current_iteration} already at max_iterations "
                f"{max_iterations}"
            ),
            unresolved=["iteration_limit"],
        )

    if not state.get("plan"):
        return _failure_update(
            iteration=current_iteration,
            summary="missing plan",
            error_type="invalid_input",
            message="plan is required before coding",
            unresolved=["plan"],
        )

    workspace_path = state.get("workspace_path")
    if not workspace_path:
        raise ValueError("workspace_path is required for coding")

    try:
        plan = ProjectPlan.model_validate(state["plan"])
        validate_plan(plan)
    except (ValidationError, PlanValidationError) as exc:
        return _failure_update(
            iteration=current_iteration,
            summary="invalid plan",
            error_type="invalid_plan",
            message=str(exc),
            unresolved=["invalid_plan"],
        )

    current_task = dict(state.get("current_task") or {})
    check_retry_count = int(state.get("check_retry_count") or 0)
    candidate = candidate_dir(workspace_path)
    tools = WorkspaceFileTools(
        candidate,
        max_file_size=max_file_size,
        max_project_size=max_project_size,
        max_generated_files=max_generated_files,
    )
    existing_files = tools.list_files()
    findings = extract_findings(state)
    user_request = str(state.get("user_request") or plan.objective)
    coder_result_prior = dict(state.get("coder_result") or {})
    patch_targets = collect_patch_targets(
        current_task=current_task,
        coder_result=coder_result_prior,
        existing_files=existing_files,
    )
    check_feedback = collect_check_feedback(state)
    patch_file_contents = (
        load_patch_file_contents(tools, patch_targets)
        if check_retry_count > 0 and patch_targets
        else {}
    )
    mode = select_coder_mode(state, existing_files)
    plan_diff = dict(state.get("plan_diff") or {})

    messages: list[Any] = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=build_coder_prompt(
                user_request=user_request,
                plan=plan,
                iteration=current_iteration,
                existing_files=existing_files,
                findings=findings,
                mode=mode,
                plan_diff=plan_diff,
                current_task=current_task,
                check_retry_count=check_retry_count,
                patch_targets=patch_targets,
                check_feedback=check_feedback,
                patch_file_contents=patch_file_contents,
            )
        ),
    ]

    model: Any = llm if llm is not None else create_coder_llm()

    try:
        _, tool_call_count, summary = run_tool_loop(
            model,
            tools,
            messages,
            max_tool_calls=max_tool_calls,
            max_model_retries=max_model_retries,
        )
    except CoderLimitError as exc:
        return _failure_update(
            iteration=next_iteration,
            summary="tool-call limit exceeded",
            error_type="tool_limit",
            message=str(exc),
            tools=tools,
            plan=plan,
            unresolved=[str(exc)],
        )
    except TimeoutError as exc:
        return _failure_update(
            iteration=next_iteration,
            summary="coder model timed out",
            error_type="model_timeout",
            message=str(exc),
            tools=tools,
            plan=plan,
        )
    except Exception as exc:  # noqa: BLE001 - map unexpected failures for routing
        logger.exception("coder failed")
        return _failure_update(
            iteration=next_iteration,
            summary="coder failed",
            error_type="coder_error",
            message=str(exc),
            tools=tools,
            plan=plan,
        )

    result = build_coder_result(
        tools=tools,
        plan=plan,
        findings=findings,
        summary=summary,
        tool_call_count=tool_call_count,
        current_task=current_task,
    )

    if check_retry_count > 0 and patch_targets:
        mutated = {
            _normalize_path(path)
            for path in (result.created_files + result.modified_files)
        }
        untouched = [path for path in patch_targets if path not in mutated]
        if not mutated:
            # Soft-fail: keep routing through syntax/validation so the
            # dispatcher can retry again with check feedback.
            issue = (
                "feedback patch made no file changes; expected edits for: "
                + ", ".join(patch_targets)
            )
            if issue not in result.unresolved_issues:
                result.unresolved_issues.append(issue)
            result.summary = (
                (result.summary.rstrip() + " ").lstrip()
                + "Feedback patch incomplete: no files were modified."
            ).strip()
            logger.warning(
                "feedback patch made no changes for check_retry_count=%s "
                "targets=%s",
                check_retry_count,
                patch_targets,
            )
        elif untouched:
            logger.info(
                "feedback patch left %s target(s) unchanged for "
                "check_retry_count=%s: %s",
                len(untouched),
                check_retry_count,
                untouched,
            )

    # Missing mandatory in-scope files are a soft failure only when nothing
    # was produced; otherwise surface them in unresolved_issues and return
    # to the dispatcher so the remaining tasks (or review) can run.
    missing = [path for path, ok in result.manifest_compliance.items() if not ok]
    if missing and not (
        result.created_files or result.modified_files or existing_files
    ):
        return _failure_update(
            iteration=next_iteration,
            summary=result.summary,
            error_type="manifest_incomplete",
            message="missing_manifest_files: " + ", ".join(missing),
            tools=tools,
            plan=plan,
            unresolved=result.unresolved_issues,
        )

    return {
        "generated_files": tools.list_files(),
        "file_hashes": tools.file_hashes(),
        "coder_result": result.model_dump(),
        "iteration": next_iteration,
        "status": "reviewing",
        "errors": [],
    }


# Re-export AIMessage for tests that assemble mock tool-call transcripts.
__all__ = [
    "AIMessage",
    "CoderLimitError",
    "MAX_CODER_ITERATIONS",
    "MAX_MODEL_RETRIES",
    "MAX_TOOL_CALLS_PER_ITERATION",
    "build_coder_prompt",
    "build_coder_result",
    "coder_node",
    "collect_check_feedback",
    "collect_patch_targets",
    "create_coder_llm",
    "extract_findings",
    "load_patch_file_contents",
    "run_tool_loop",
    "select_coder_mode",
    "topological_file_order",
    "validate_plan",
]
