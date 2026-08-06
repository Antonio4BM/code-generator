"""Hybrid deterministic and heuristic integration-check node.

This node is not an LLM agent. It inspects the candidate workspace to
verify that generated files are connected: local imports resolve, HTML
assets exist, frontend API calls align with backend routes, and split
UI+API apps appear to serve static assets. Failures populate
``integration_feedback`` so the dispatcher can tighten the coder prompt.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from codegen_workflow.state import WorkflowState
from codegen_workflow.workspace import candidate_dir

# Relative path segments skipped while walking the candidate tree.
_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
    }
)

_PYTHON_SUFFIXES = frozenset({".py", ".pyw"})
_JAVASCRIPT_SUFFIXES = frozenset({".js", ".mjs", ".cjs"})
_HTML_SUFFIXES = frozenset({".html", ".htm"})
_CSS_SUFFIXES = frozenset({".css"})

# Stdlib / common third-party roots that should not be treated as local.
_PYTHON_EXTERNAL_ROOTS = frozenset(
    {
        "abc",
        "asyncio",
        "collections",
        "concurrent",
        "contextlib",
        "copy",
        "csv",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "functools",
        "hashlib",
        "http",
        "importlib",
        "io",
        "itertools",
        "json",
        "logging",
        "math",
        "os",
        "pathlib",
        "pickle",
        "re",
        "shutil",
        "socket",
        "sqlite3",
        "string",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "time",
        "typing",
        "unittest",
        "urllib",
        "uuid",
        "warnings",
        "flask",
        "fastapi",
        "pydantic",
        "sqlalchemy",
        "django",
        "starlette",
        "uvicorn",
        "gunicorn",
        "requests",
        "httpx",
        "numpy",
        "pandas",
        "pytest",
        "click",
        "typer",
        "dotenv",
        "jinja2",
        "werkzeug",
        "aiohttp",
        "bs4",
        "PIL",
        "yaml",
        "toml",
        "orjson",
    }
)

_JS_EXTERNAL_ROOTS = frozenset(
    {
        "fs",
        "path",
        "http",
        "https",
        "url",
        "os",
        "util",
        "events",
        "stream",
        "crypto",
        "buffer",
        "express",
        "cors",
        "dotenv",
        "body-parser",
        "react",
        "react-dom",
        "vue",
        "axios",
        "lodash",
        "jquery",
    }
)

# Patterns that suggest a backend HTTP server file.
_BACKEND_HINT_RE = re.compile(
    r"\b("
    r"Flask|fastapi|FastAPI|APIRouter|uvicorn|aiohttp|"
    r"express\s*\(|http\.createServer|BaseHTTPRequestHandler|"
    r"@app\.(get|post|put|patch|delete|route)|"
    r"app\.(get|post|put|patch|delete|use)\s*\("
    r")\b",
    re.IGNORECASE,
)

# Patterns that suggest static / UI asset serving from the backend.
_STATIC_SERVE_RE = re.compile(
    r"("
    r"StaticFiles|send_from_directory|send_file|FileResponse|"
    r"static_folder|express\.static|app\.use\([^)]*static|"
    r"serve.*index\.html|open\([^)]*index\.html|"
    r"Path\([^)]*index\.html|read_text\([^)]*index\.html|"
    r"Response\([^)]*html|content_type\s*=\s*['\"]text/html"
    r")",
    re.IGNORECASE,
)

# Backend route declarations (Flask / FastAPI / Express-ish).
_BACKEND_ROUTE_RE = re.compile(
    r"""(?:@[\w.]+\.(?:route|get|post|put|patch|delete|head|options)\(\s*"""
    r"""['"]([^'"]+)['"]"""
    r"""|"""
    r"""(?:app|router|api)\.(?:get|post|put|patch|delete|head|options|use)\(\s*"""
    r"""['"]([^'"]+)['"])""",
    re.IGNORECASE,
)

# Frontend HTTP call path literals.
_FRONTEND_API_RE = re.compile(
    r"""(?:fetch|axios\.(?:get|post|put|patch|delete|request)|"""
    r"""\$\.(?:get|post|ajax)|XMLHttpRequest)"""
    r"""[^;]{0,120}?['"`](/[^'"`\s]*)['"`]""",
    re.IGNORECASE,
)

# HTML local asset references.
_HTML_ASSET_RE = re.compile(
    r"""(?:src|href)\s*=\s*['"]([^'"]+)['"]""",
    re.IGNORECASE,
)

# Relative / project JS imports and requires.
_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+(?:[^'"]+\s+from\s+)?|require\s*\(\s*)['"]([^'"]+)['"]""",
    re.IGNORECASE,
)

# Stub / placeholder heuristics.
_STUB_MARKERS = (
    "todo: implement",
    "not implemented",
    "pass  # stub",
    "raise NotImplementedError",
    "// TODO",
    "/* TODO",
)

_MIN_NONEMPTY_BYTES = 8


def _normalize(path: str) -> str:
    """Normalize a relative path to posix form without a leading ``./``.

    Args:
        path: Raw relative path string.

    Returns:
        Normalized posix relative path.
    """
    return path.replace("\\", "/").lstrip("./")


def _is_under_skipped_dir(relative: Path) -> bool:
    """Return whether a relative path sits under an ignored directory.

    Args:
        relative: Path relative to the candidate root.

    Returns:
        True when any path segment is in :data:`_SKIP_DIR_NAMES`.
    """
    return any(part in _SKIP_DIR_NAMES for part in relative.parts)


def _list_project_files(candidate: Path) -> list[str]:
    """List relative file paths under the candidate workspace.

    Args:
        candidate: Absolute candidate directory.

    Returns:
        Sorted relative posix paths.
    """
    if not candidate.is_dir():
        return []
    found: list[str] = []
    for path in candidate.rglob("*"):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(candidate)
        except ValueError:
            continue
        if _is_under_skipped_dir(relative):
            continue
        found.append(relative.as_posix())
    return sorted(found)


def _read_text(candidate: Path, relative: str) -> str | None:
    """Read a UTF-8 workspace file, returning ``None`` on failure.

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


def _existing_set(files: list[str]) -> set[str]:
    """Build a set of normalized existing relative paths.

    Args:
        files: Relative project file paths.

    Returns:
        Normalized path set.
    """
    return {_normalize(path) for path in files}


def _looks_external_url(ref: str) -> bool:
    """Return whether an HTML/JS reference points outside the project.

    Args:
        ref: Asset or API reference string.

    Returns:
        True for absolute URLs, data URIs, mailto, anchors, etc.
    """
    lowered = ref.strip().lower()
    return (
        lowered.startswith(
            (
                "http://",
                "https://",
                "//",
                "data:",
                "mailto:",
                "tel:",
                "javascript:",
                "#",
            )
        )
        or lowered.startswith("{{")
        or "${" in ref
    )


def check_manifest_files(
    plan: dict[str, Any] | None,
    existing: set[str],
) -> list[str]:
    """Deterministically verify plan manifest paths exist on disk.

    Args:
        plan: Planner plan dictionary, if present.
        existing: Set of relative files in the candidate workspace.

    Returns:
        Feedback strings for missing manifest entries.
    """
    if not plan or not isinstance(plan, dict):
        return []
    manifest = plan.get("file_manifest") or []
    if not isinstance(manifest, list):
        return []
    feedback: list[str] = []
    for entry in manifest:
        if isinstance(entry, dict):
            path = _normalize(str(entry.get("path") or ""))
        else:
            path = _normalize(str(entry))
        if not path:
            continue
        if path not in existing:
            feedback.append(
                f"Manifest file missing: {path}. Create it and wire it into "
                "the application entrypoints."
            )
    return feedback


def check_run_command_entrypoint(
    plan: dict[str, Any] | None,
    existing: set[str],
) -> list[str]:
    """Deterministically verify the plan run_command entrypoint exists.

    Only relative source entrypoints that appear in the plan manifest (or
    clearly look like project files referenced by the command) are
    required to exist. Interpreter binaries are ignored.

    Args:
        plan: Planner plan dictionary, if present.
        existing: Set of relative files in the candidate workspace.

    Returns:
        Feedback strings when the run entrypoint file is absent.
    """
    if not plan or not isinstance(plan, dict):
        return []
    run_command = str(plan.get("run_command") or "").strip()
    if not run_command:
        return []

    manifest_paths: set[str] = set()
    for entry in plan.get("file_manifest") or []:
        if isinstance(entry, dict):
            path = _normalize(str(entry.get("path") or ""))
        else:
            path = _normalize(str(entry))
        if path:
            manifest_paths.add(path)

    tokens = run_command.replace("=", " ").split()
    candidates: list[str] = []
    for token in tokens:
        cleaned = token.strip("\"'")
        if cleaned.endswith((".py", ".js", ".mjs", ".cjs", ".html", ".sh")):
            candidates.append(_normalize(cleaned))

    # ``python -m package.module`` style: map to package/module.py.
    if "-m" in tokens:
        try:
            module = tokens[tokens.index("-m") + 1]
        except (ValueError, IndexError):
            module = ""
        if module and not module.startswith("-"):
            module_path = _normalize(module.replace(".", "/") + ".py")
            package_init = _normalize(module.replace(".", "/") + "/__init__.py")
            if module_path not in existing and package_init not in existing:
                package_dir = _normalize(module.split(".", 1)[0])
                if not any(
                    path == package_dir or path.startswith(package_dir + "/")
                    for path in existing
                ):
                    return [
                        f"run_command module entrypoint not found for "
                        f"{module!r}. Ensure the package exists and is "
                        "importable from the project root."
                    ]
            return []

    feedback: list[str] = []
    for path in candidates:
        if path.startswith("/"):
            continue
        # Prefer validating entrypoints declared in the manifest; ignore
        # stale command tokens that are neither on disk nor planned.
        if path not in existing and (path in manifest_paths or not manifest_paths):
            feedback.append(
                f"run_command references missing file {path}. Create it or "
                "update run_command so the wired app can start."
            )
    return feedback


def _python_module_to_candidates(module: str) -> list[str]:
    """Map a dotted Python import to possible relative file paths.

    Args:
        module: Dotted module name (no leading dots).

    Returns:
        Candidate relative paths for the module.
    """
    parts = [part for part in module.split(".") if part]
    if not parts:
        return []
    base = "/".join(parts)
    return [f"{base}.py", f"{base}/__init__.py"]


def check_python_imports(candidate: Path, files: list[str]) -> list[str]:
    """Deterministically verify local Python imports resolve to files.

    Absolute imports whose first segment matches an existing top-level
    project package/module are treated as local. Stdlib and common
    third-party packages are ignored.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Feedback strings for unresolved local imports.
    """
    existing = _existing_set(files)
    top_level = {
        path.split("/", 1)[0].removesuffix(".py")
        for path in existing
        if path.endswith(".py") or "/" in path
    }
    feedback: list[str] = []

    for relative in files:
        if Path(relative).suffix.lower() not in _PYTHON_SUFFIXES:
            continue
        source = _read_text(candidate, relative)
        if source is None:
            continue
        try:
            tree = ast.parse(source, filename=relative)
        except SyntaxError:
            # Syntax check owns parse failures; skip here.
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in _PYTHON_EXTERNAL_ROOTS or root not in top_level:
                        continue
                    candidates = _python_module_to_candidates(alias.name)
                    if candidates and not any(path in existing for path in candidates):
                        feedback.append(
                            f"{relative}: import {alias.name!r} does not resolve "
                            "to a project file. Add the module or fix the import."
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    # Relative import: resolve against the importing file.
                    importer = Path(relative)
                    base_dir = importer.parent
                    for _ in range(node.level - 1):
                        base_dir = base_dir.parent if base_dir != Path(".") else base_dir
                    module_name = node.module or ""
                    if module_name:
                        target = (base_dir / Path(*module_name.split("."))).as_posix()
                    else:
                        target = base_dir.as_posix()
                    candidates = [
                        _normalize(f"{target}.py"),
                        _normalize(f"{target}/__init__.py"),
                    ]
                    if target in {".", ""}:
                        continue
                    if not any(path in existing for path in candidates):
                        names = ", ".join(alias.name for alias in node.names) or "*"
                        feedback.append(
                            f"{relative}: relative import of {names!r} from "
                            f"{module_name or '.'!r} does not resolve. Fix the "
                            "package layout or import path."
                        )
                    continue

                if not node.module:
                    continue
                root = node.module.split(".", 1)[0]
                if root in _PYTHON_EXTERNAL_ROOTS or root not in top_level:
                    continue
                candidates = _python_module_to_candidates(node.module)
                if candidates and not any(path in existing for path in candidates):
                    feedback.append(
                        f"{relative}: from-import {node.module!r} does not "
                        "resolve to a project file. Add the module or fix "
                        "the import."
                    )
    return feedback


def check_javascript_imports(candidate: Path, files: list[str]) -> list[str]:
    """Deterministically verify relative JS imports/requires resolve.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Feedback strings for unresolved relative JS modules.
    """
    existing = _existing_set(files)
    feedback: list[str] = []

    for relative in files:
        if Path(relative).suffix.lower() not in _JAVASCRIPT_SUFFIXES:
            continue
        source = _read_text(candidate, relative)
        if source is None:
            continue
        for match in _JS_IMPORT_RE.finditer(source):
            spec = match.group(1).strip()
            if not spec or _looks_external_url(spec):
                continue
            if not (spec.startswith("./") or spec.startswith("../") or spec.startswith("/")):
                # Bare package name — treat as external unless it matches a local file.
                if spec.split("/", 1)[0] in _JS_EXTERNAL_ROOTS:
                    continue
                continue
            if spec.startswith("/"):
                target = _normalize(spec.lstrip("/"))
            else:
                target = _normalize((Path(relative).parent / spec).as_posix())

            candidates = [target]
            if not Path(target).suffix:
                candidates.extend(
                    [
                        f"{target}.js",
                        f"{target}.mjs",
                        f"{target}.cjs",
                        f"{target}/index.js",
                    ]
                )
            if not any(path in existing for path in candidates):
                feedback.append(
                    f"{relative}: JS import/require {spec!r} does not resolve "
                    "to a project file. Create the module or fix the path."
                )
    return feedback


def check_html_asset_references(candidate: Path, files: list[str]) -> list[str]:
    """Deterministically verify local HTML script/link targets exist.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Feedback strings for missing referenced assets.
    """
    existing = _existing_set(files)
    feedback: list[str] = []

    for relative in files:
        if Path(relative).suffix.lower() not in _HTML_SUFFIXES:
            continue
        source = _read_text(candidate, relative)
        if source is None:
            continue
        for match in _HTML_ASSET_RE.finditer(source):
            ref = match.group(1).strip()
            if not ref or _looks_external_url(ref):
                continue
            # Only check likely code/style assets.
            lowered = ref.lower().split("?", 1)[0].split("#", 1)[0]
            if not lowered.endswith(
                (".js", ".mjs", ".cjs", ".css", ".html", ".htm", ".svg", ".json")
            ):
                continue
            if lowered.startswith("/"):
                target = _normalize(lowered.lstrip("/"))
            else:
                target = _normalize((Path(relative).parent / lowered).as_posix())
            if target not in existing:
                feedback.append(
                    f"{relative}: references missing asset {ref!r} "
                    f"(expected {target}). Add the file or update the HTML."
                )
    return feedback


def _extract_backend_routes(candidate: Path, files: list[str]) -> set[str]:
    """Extract declared HTTP route paths from backend-looking sources.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Set of route path strings (for example ``/api/items``).
    """
    routes: set[str] = set()
    for relative in files:
        suffix = Path(relative).suffix.lower()
        if suffix not in _PYTHON_SUFFIXES | _JAVASCRIPT_SUFFIXES:
            continue
        source = _read_text(candidate, relative)
        if source is None or not _BACKEND_HINT_RE.search(source):
            continue
        for match in _BACKEND_ROUTE_RE.finditer(source):
            route = (match.group(1) or match.group(2) or "").strip()
            if route:
                routes.add(route.split("?", 1)[0])
    return routes


def _extract_frontend_api_paths(candidate: Path, files: list[str]) -> set[str]:
    """Extract frontend HTTP call paths from JS and HTML inline scripts.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Set of absolute-path API strings used by the frontend.
    """
    paths: set[str] = set()
    for relative in files:
        suffix = Path(relative).suffix.lower()
        if suffix not in _JAVASCRIPT_SUFFIXES | _HTML_SUFFIXES:
            continue
        source = _read_text(candidate, relative)
        if source is None:
            continue
        for match in _FRONTEND_API_RE.finditer(source):
            api_path = match.group(1).strip()
            if api_path and not _looks_external_url(api_path):
                paths.add(api_path.split("?", 1)[0])
    return paths


def _route_covers(route: str, api_path: str) -> bool:
    """Return whether a backend route pattern covers a frontend API path.

    Args:
        route: Declared backend route (may include ``<id>`` or ``:id``).
        api_path: Frontend request path.

    Returns:
        True when the paths are considered aligned.
    """
    if route == api_path:
        return True
    # Parameterized Flask/FastAPI/Express segments.
    route_pattern = re.sub(r"<[^>]+>|:[A-Za-z_][\w]*|\{[^}]+\}", "[^/]+", route)
    route_pattern = "^" + route_pattern.rstrip("/") + "/?$"
    try:
        return re.match(route_pattern, api_path) is not None
    except re.error:
        return False


def check_api_path_alignment(candidate: Path, files: list[str]) -> list[str]:
    """Deterministically compare frontend API calls to backend routes.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Feedback for frontend paths with no matching backend route.
    """
    backend_routes = _extract_backend_routes(candidate, files)
    frontend_paths = _extract_frontend_api_paths(candidate, files)
    if not frontend_paths or not backend_routes:
        return []

    feedback: list[str] = []
    for api_path in sorted(frontend_paths):
        if any(_route_covers(route, api_path) for route in backend_routes):
            continue
        feedback.append(
            f"Frontend calls {api_path!r} but no matching backend route was "
            f"found (declared routes: {', '.join(sorted(backend_routes))}). "
            "Align fetch/XHR paths with real server routes."
        )
    return feedback


def detect_split_ui_api(candidate: Path, files: list[str], plan: dict[str, Any] | None) -> bool:
    """Heuristically detect a split frontend + backend application.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.
        plan: Optional planner plan dictionary.

    Returns:
        True when both UI assets and an HTTP backend appear present.
    """
    has_html = any(Path(path).suffix.lower() in _HTML_SUFFIXES for path in files)
    has_css_or_js = any(
        Path(path).suffix.lower() in _JAVASCRIPT_SUFFIXES | _CSS_SUFFIXES for path in files
    )
    has_ui = has_html or (
        has_css_or_js
        and any(
            part in path.lower()
            for path in files
            for part in ("static/", "frontend/", "public/", "templates/", "index.")
        )
    )

    has_backend = False
    for relative in files:
        suffix = Path(relative).suffix.lower()
        if suffix not in _PYTHON_SUFFIXES | _JAVASCRIPT_SUFFIXES:
            continue
        source = _read_text(candidate, relative)
        if source and _BACKEND_HINT_RE.search(source):
            has_backend = True
            break

    if has_ui and has_backend:
        return True

    if plan and isinstance(plan, dict):
        haystack = " ".join(
            [
                str(plan.get("architecture_pattern") or ""),
                str(plan.get("objective") or ""),
                str(plan.get("framework") or ""),
                " ".join(str(item) for item in (plan.get("assumptions") or [])),
            ]
        ).lower()
        markers = (
            "frontend",
            "backend",
            "full stack",
            "fullstack",
            "ui+api",
            "ui / api",
            "rest api",
            "spa",
        )
        if has_backend and any(marker in haystack for marker in markers):
            return True
        tasks = plan.get("tasks") or []
        if isinstance(tasks, list):
            for task in tasks:
                if not isinstance(task, dict):
                    continue
                task_text = " ".join(
                    [
                        str(task.get("title") or ""),
                        str(task.get("description") or ""),
                        " ".join(str(item) for item in (task.get("acceptance_criteria") or [])),
                    ]
                ).lower()
                if any(
                    marker in task_text
                    for marker in ("integrat", "wiring", "serve the ui", "static asset")
                ):
                    if has_ui or has_backend:
                        return True
    return False


def check_static_serving(candidate: Path, files: list[str]) -> list[str]:
    """Heuristically verify a backend appears to serve UI/static assets.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Feedback when a split app lacks static/UI serving signals.
    """
    backend_sources: list[str] = []
    for relative in files:
        suffix = Path(relative).suffix.lower()
        if suffix not in _PYTHON_SUFFIXES | _JAVASCRIPT_SUFFIXES:
            continue
        source = _read_text(candidate, relative)
        if source and _BACKEND_HINT_RE.search(source):
            backend_sources.append(source)

    if not backend_sources:
        return [
            "Split UI/API project has no detectable HTTP backend that serves "
            "routes. Wire a server entrypoint that exposes API routes and "
            "serves the UI."
        ]

    if any(_STATIC_SERVE_RE.search(source) for source in backend_sources):
        return []

    html_files = [path for path in files if Path(path).suffix.lower() in _HTML_SUFFIXES]
    if not html_files:
        return []

    return [
        "Backend does not appear to serve UI/static assets (no StaticFiles, "
        "send_from_directory, express.static, or index.html serving found). "
        f"Wire the server to serve {html_files[0]} and related JS/CSS so "
        "run_command starts a usable full app."
    ]


def check_orphan_frontend_assets(candidate: Path, files: list[str]) -> list[str]:
    """Heuristically flag frontend assets never referenced by HTML/backend.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Feedback for likely orphan JS/CSS assets in a split app.
    """
    html_files = [path for path in files if Path(path).suffix.lower() in _HTML_SUFFIXES]
    asset_files = [
        path
        for path in files
        if Path(path).suffix.lower() in _JAVASCRIPT_SUFFIXES | _CSS_SUFFIXES
    ]
    if not html_files or not asset_files:
        return []

    referenced: set[str] = set()
    for relative in html_files:
        source = _read_text(candidate, relative)
        if source is None:
            continue
        for match in _HTML_ASSET_RE.finditer(source):
            ref = match.group(1).strip()
            if not ref or _looks_external_url(ref):
                continue
            lowered = ref.split("?", 1)[0].split("#", 1)[0]
            if lowered.startswith("/"):
                referenced.add(_normalize(lowered.lstrip("/")))
            else:
                referenced.add(
                    _normalize((Path(relative).parent / lowered).as_posix())
                )

    # Backend may reference assets by basename when serving a static folder.
    backend_blob = ""
    for relative in files:
        if Path(relative).suffix.lower() not in _PYTHON_SUFFIXES | _JAVASCRIPT_SUFFIXES:
            continue
        source = _read_text(candidate, relative)
        if source and _BACKEND_HINT_RE.search(source):
            backend_blob += "\n" + source

    feedback: list[str] = []
    for asset in asset_files:
        basename = Path(asset).name
        if asset in referenced or basename in backend_blob:
            continue
        # Ignore common bundler/vendor leftovers.
        if basename in {"package.json", "package-lock.json"}:
            continue
        feedback.append(
            f"Frontend asset {asset} is not referenced by any HTML page and "
            "is not mentioned by the backend. Link it from the UI entry page "
            "or serve it explicitly."
        )
    return feedback


def check_stub_markers(candidate: Path, files: list[str]) -> list[str]:
    """Heuristically detect empty or stubbed source files.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.

    Returns:
        Feedback for source files that look unfinished.
    """
    feedback: list[str] = []
    for relative in files:
        suffix = Path(relative).suffix.lower()
        if suffix not in _PYTHON_SUFFIXES | _JAVASCRIPT_SUFFIXES | _HTML_SUFFIXES:
            continue
        # Empty package markers are valid Python packaging, not stubs.
        if Path(relative).name == "__init__.py":
            continue
        path = candidate / relative
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size < _MIN_NONEMPTY_BYTES:
            feedback.append(
                f"{relative}: file is empty or nearly empty. Implement the "
                "required behavior instead of leaving a stub."
            )
            continue
        source = _read_text(candidate, relative)
        if source is None:
            continue
        lowered = source.lower()
        for marker in _STUB_MARKERS:
            if marker.lower() in lowered:
                feedback.append(
                    f"{relative}: contains stub marker {marker!r}. Replace "
                    "placeholders with working integration code."
                )
                break
    return feedback


def check_frontend_crud_completeness(
    candidate: Path,
    files: list[str],
    plan: dict[str, Any] | None,
) -> list[str]:
    """Require full user/device UI CRUD when the plan asks for it.

    Args:
        candidate: Absolute candidate directory.
        files: Relative project file paths.
        plan: Optional planner plan dictionary.

    Returns:
        Feedback when the UI is missing required CRUD operations.
    """
    if not plan or not isinstance(plan, dict):
        return []

    requirement_bits: list[str] = [str(plan.get("objective") or "")]
    for key in ("stories", "tasks", "epics"):
        for item in plan.get(key) or []:
            if not isinstance(item, dict):
                continue
            requirement_bits.append(str(item.get("title") or ""))
            requirement_bits.append(str(item.get("description") or ""))
            for criterion in item.get("acceptance_criteria") or []:
                requirement_bits.append(str(criterion))
    requirements = " ".join(requirement_bits).lower()
    if "user" not in requirements or "device" not in requirements:
        return []
    if not any(
        token in requirements
        for token in ("create", "update", "delete", "crud", "frontend", "ui")
    ):
        return []

    ui_files = [
        path
        for path in files
        if Path(path).suffix.lower() in {".html", ".js", ".css"}
    ]
    if not ui_files:
        return []

    contents: dict[str, str] = {}
    for relative in ui_files:
        text = _read_text(candidate, relative)
        if text:
            contents[relative] = text
    if not contents:
        return []

    # Reuse the validation CRUD requirements against a synthetic task that
    # asks for full user+device CRUD so incomplete packaged apps fail here.
    from codegen_workflow.nodes.validation import collect_crud_requirement_feedback

    synthetic_task = {
        "title": "Frontend user and device management",
        "description": "UI CRUD for users and devices",
        "acceptance_criteria": [
            "creating, updating, and deleting users",
            "creating, updating, and deleting devices",
        ],
        "files": ui_files,
    }
    return collect_crud_requirement_feedback(
        current_task=synthetic_task,
        file_contents=contents,
    )


def collect_integration_feedback(
    candidate: Path,
    *,
    plan: dict[str, Any] | None,
    files: list[str] | None = None,
) -> list[str]:
    """Run deterministic and heuristic integration checks.

    Args:
        candidate: Absolute candidate directory.
        plan: Optional planner plan dictionary.
        files: Optional precomputed relative file list.

    Returns:
        Deduplicated feedback strings describing integration problems.
    """
    project_files = files if files is not None else _list_project_files(candidate)
    existing = _existing_set(project_files)
    feedback: list[str] = []

    # Deterministic checks (always).
    feedback.extend(check_manifest_files(plan, existing))
    feedback.extend(check_run_command_entrypoint(plan, existing))
    feedback.extend(check_python_imports(candidate, project_files))
    feedback.extend(check_javascript_imports(candidate, project_files))
    feedback.extend(check_html_asset_references(candidate, project_files))
    feedback.extend(check_api_path_alignment(candidate, project_files))

    # Heuristic checks for split UI + API apps.
    if detect_split_ui_api(candidate, project_files, plan):
        feedback.extend(check_static_serving(candidate, project_files))
        feedback.extend(check_orphan_frontend_assets(candidate, project_files))

    # Soft stub detection for any project with sources.
    feedback.extend(check_stub_markers(candidate, project_files))

    # Fail incomplete user/device admin UIs before packaging.
    feedback.extend(
        check_frontend_crud_completeness(candidate, project_files, plan)
    )

    # Deduplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for item in feedback:
        text = item.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        unique.append(text)
    return unique


def integration_check_node(state: WorkflowState) -> dict[str, Any]:
    """Run hybrid integration checks over the candidate workspace.

    Combines deterministic checks (manifest presence, local imports,
    HTML asset refs, API path alignment, run_command entrypoint) with
    heuristics for split frontend/backend apps (static serving, orphan
    assets, stub markers). Failures return ``integration_feedback`` for
    the dispatcher to fold into the next coder prompt.

    Args:
        state: Shared workflow state after every plan task has passed
            syntax check and per-task validation.

    Returns:
        Partial state update with ``integration_check_passed``,
        ``integration_feedback``, and a routing ``status``. Does not
        select the next graph node.
    """
    workspace_path = state.get("workspace_path")
    if not workspace_path:
        feedback = ["workspace_path is required before integration checking"]
        return {
            "integration_check_passed": False,
            "integration_feedback": feedback,
            "status": "integration_check_failed",
            "errors": [{"type": "integration_check_failed", "message": feedback[0]}],
        }

    candidate = candidate_dir(workspace_path)
    if not candidate.is_dir():
        feedback = [f"candidate workspace missing: {candidate}"]
        return {
            "integration_check_passed": False,
            "integration_feedback": feedback,
            "status": "integration_check_failed",
            "errors": [{"type": "integration_check_failed", "message": feedback[0]}],
        }

    plan = state.get("plan")
    plan_dict = plan if isinstance(plan, dict) else None
    files = _list_project_files(candidate)
    if not files:
        feedback = [
            "Candidate workspace has no project files to integrate. "
            "Generate the planned sources and wire them together."
        ]
        return {
            "integration_check_passed": False,
            "integration_feedback": feedback,
            "status": "integration_check_failed",
            "errors": [{"type": "integration_check_failed", "message": feedback[0]}],
        }

    feedback = collect_integration_feedback(candidate, plan=plan_dict, files=files)
    if feedback:
        return {
            "integration_check_passed": False,
            "integration_feedback": feedback,
            "status": "integration_check_failed",
            "errors": [
                {
                    "type": "integration_check_failed",
                    "message": "; ".join(feedback[:5]),
                }
            ],
        }

    return {
        "integration_check_passed": True,
        "integration_feedback": [],
        "status": "reviewing",
        "errors": [],
    }


__all__ = [
    "check_api_path_alignment",
    "check_frontend_crud_completeness",
    "check_html_asset_references",
    "check_javascript_imports",
    "check_manifest_files",
    "check_orphan_frontend_assets",
    "check_python_imports",
    "check_run_command_entrypoint",
    "check_static_serving",
    "check_stub_markers",
    "collect_integration_feedback",
    "detect_split_ui_api",
    "integration_check_node",
]
