"""Unit tests for the hybrid integration-check node."""

from __future__ import annotations

from pathlib import Path

from codegen_workflow.nodes.integration_check import (
    check_api_path_alignment,
    check_html_asset_references,
    check_manifest_files,
    check_python_imports,
    check_static_serving,
    detect_split_ui_api,
    integration_check_node,
)


def _workspace(tmp_path: Path) -> Path:
    """Create a minimal workspace with a candidate directory."""
    candidate = tmp_path / "candidate"
    candidate.mkdir(parents=True)
    return tmp_path


def _write(candidate: Path, relative: str, content: str) -> None:
    """Write a UTF-8 file under the candidate tree."""
    path = candidate / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_integration_check_requires_workspace_path() -> None:
    """Missing workspace_path fails the integration stage explicitly."""
    update = integration_check_node({})
    assert update["integration_check_passed"] is False
    assert update["status"] == "integration_check_failed"
    assert update["integration_feedback"]


def test_integration_check_passes_simple_connected_python(tmp_path: Path) -> None:
    """A small Python package with resolvable imports passes."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(candidate, "app.py", "from helpers import greet\n\nprint(greet())\n")
    _write(candidate, "helpers.py", "def greet() -> str:\n    return 'hi'\n")

    update = integration_check_node(
        {
            "workspace_path": str(workspace),
            "plan": {
                "file_manifest": [
                    {"path": "app.py", "purpose": "entry"},
                    {"path": "helpers.py", "purpose": "util"},
                ],
                "run_command": "python app.py",
            },
        }
    )

    assert update["integration_check_passed"] is True
    assert update["integration_feedback"] == []
    assert update["status"] == "reviewing"


def test_integration_check_fails_broken_python_import(tmp_path: Path) -> None:
    """Unresolved local Python imports fail with actionable feedback."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(candidate, "pkg/__init__.py", "from pkg.gone import x\n")

    feedback = check_python_imports(candidate, ["pkg/__init__.py"])
    assert any("gone" in item for item in feedback)


def test_integration_check_fails_missing_manifest_file(tmp_path: Path) -> None:
    """Missing plan manifest paths are reported."""
    workspace = _workspace(tmp_path)
    _write(workspace / "candidate", "app.py", "print('ok')\n")

    feedback = check_manifest_files(
        {"file_manifest": [{"path": "app.py"}, {"path": "missing.py"}]},
        {"app.py"},
    )
    assert any("missing.py" in item for item in feedback)

    update = integration_check_node(
        {
            "workspace_path": str(workspace),
            "plan": {
                "file_manifest": [
                    {"path": "app.py", "purpose": "entry"},
                    {"path": "missing.py", "purpose": "extra"},
                ],
                "run_command": "python app.py",
            },
        }
    )
    assert update["integration_check_passed"] is False
    assert update["status"] == "integration_check_failed"


def test_integration_check_fails_missing_html_asset(tmp_path: Path) -> None:
    """HTML references to missing JS/CSS assets fail."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(
        candidate,
        "index.html",
        "<html><script src='app.js'></script></html>\n",
    )

    feedback = check_html_asset_references(candidate, ["index.html"])
    assert any("app.js" in item for item in feedback)


def test_integration_check_fails_api_path_mismatch(tmp_path: Path) -> None:
    """Frontend fetch paths that do not match backend routes fail."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(
        candidate,
        "server.py",
        "from flask import Flask\n"
        "app = Flask(__name__)\n"
        "@app.get('/api/items')\n"
        "def items():\n"
        "    return []\n",
    )
    _write(
        candidate,
        "static/app.js",
        "fetch('/api/users').then(r => r.json());\n",
    )

    feedback = check_api_path_alignment(
        candidate,
        ["server.py", "static/app.js"],
    )
    assert any("/api/users" in item for item in feedback)


def test_integration_check_passes_aligned_split_app(tmp_path: Path) -> None:
    """A wired Flask + HTML/JS app with matching routes passes."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(
        candidate,
        "server.py",
        "from flask import Flask, send_from_directory\n"
        "app = Flask(__name__, static_folder='static')\n\n"
        "@app.get('/')\n"
        "def index():\n"
        "    return send_from_directory('.', 'index.html')\n\n"
        "@app.get('/api/items')\n"
        "def items():\n"
        "    return {'items': []}\n",
    )
    _write(
        candidate,
        "index.html",
        "<!doctype html><html><script src='/static/app.js'></script></html>\n",
    )
    _write(
        candidate,
        "static/app.js",
        "fetch('/api/items').then((response) => response.json());\n",
    )

    assert detect_split_ui_api(
        candidate,
        ["server.py", "index.html", "static/app.js"],
        {"architecture_pattern": "fullstack"},
    )
    assert check_static_serving(candidate, ["server.py", "index.html", "static/app.js"]) == []

    update = integration_check_node(
        {
            "workspace_path": str(workspace),
            "plan": {
                "architecture_pattern": "fullstack",
                "file_manifest": [
                    {"path": "server.py", "purpose": "api"},
                    {"path": "index.html", "purpose": "ui"},
                    {"path": "static/app.js", "purpose": "ui js"},
                ],
                "run_command": "python server.py",
            },
        }
    )
    assert update["integration_check_passed"] is True, update["integration_feedback"]
    assert update["status"] == "reviewing"


def test_integration_check_fails_when_backend_does_not_serve_ui(tmp_path: Path) -> None:
    """Split apps without static/UI serving signals fail heuristically."""
    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(
        candidate,
        "server.py",
        "from flask import Flask\n"
        "app = Flask(__name__)\n\n"
        "@app.get('/api/items')\n"
        "def items():\n"
        "    return []\n",
    )
    _write(candidate, "index.html", "<html><body>hi</body></html>\n")
    _write(
        candidate,
        "static/app.js",
        "fetch('/api/items').then((response) => response.json());\n",
    )

    update = integration_check_node(
        {
            "workspace_path": str(workspace),
            "plan": {
                "architecture_pattern": "fullstack",
                "file_manifest": [
                    {"path": "server.py", "purpose": "api"},
                    {"path": "index.html", "purpose": "ui"},
                    {"path": "static/app.js", "purpose": "ui js"},
                ],
                "run_command": "python server.py",
            },
        }
    )
    assert update["integration_check_passed"] is False
    assert any("serve" in item.lower() for item in update["integration_feedback"])


def test_dispatcher_consumes_integration_feedback(tmp_path: Path) -> None:
    """Failed integration updates expose feedback for the dispatcher."""
    workspace = _workspace(tmp_path)
    _write(workspace / "candidate", "app.py", "print('ok')\n")

    update = integration_check_node(
        {
            "workspace_path": str(workspace),
            "plan": {
                "file_manifest": [{"path": "missing.py", "purpose": "x"}],
                "run_command": "python missing.py",
            },
        }
    )
    assert update["integration_check_passed"] is False
    assert update["integration_feedback"]
    assert update["status"] == "integration_check_failed"
    assert any("missing.py" in item for item in update["integration_feedback"])


def test_integration_check_fails_incomplete_frontend_crud(tmp_path: Path) -> None:
    """Plans that require user/device UI CRUD fail when the UI is partial."""
    from codegen_workflow.nodes.integration_check import (
        check_frontend_crud_completeness,
    )

    workspace = _workspace(tmp_path)
    candidate = workspace / "candidate"
    _write(
        candidate,
        "app.py",
        "from flask import Flask, send_from_directory\n"
        "app = Flask(__name__)\n\n"
        "@app.get('/')\n"
        "def index():\n"
        "    return send_from_directory('.', 'index.html')\n\n"
        "@app.get('/api/users')\n"
        "def users():\n"
        "    return []\n\n"
        "@app.get('/api/devices')\n"
        "def devices():\n"
        "    return []\n",
    )
    _write(
        candidate,
        "index.html",
        "<!doctype html><html><script src='script.js'></script></html>\n",
    )
    _write(
        candidate,
        "script.js",
        "async function addUser() {\n"
        "  await fetch('/api/users', { method: 'POST', body: '{}' });\n"
        "}\n"
        "async function deleteUser(id) {\n"
        "  await fetch('/api/users/' + id, { method: 'DELETE' });\n"
        "}\n"
        "async function deleteDevice(id) {\n"
        "  await fetch('/api/devices/' + id, { method: 'DELETE' });\n"
        "}\n",
    )

    plan = {
        "objective": "Admin system for users and devices with frontend CRUD",
        "architecture_pattern": "fullstack",
        "stories": [
            {
                "title": "Manage users and devices",
                "description": "Create update delete users and devices in the UI",
                "acceptance_criteria": [
                    "creating, updating, and deleting users",
                    "creating, updating, and deleting devices",
                ],
            }
        ],
        "file_manifest": [
            {"path": "app.py", "purpose": "api"},
            {"path": "index.html", "purpose": "ui"},
            {"path": "script.js", "purpose": "ui js"},
        ],
        "run_command": "python app.py",
    }
    files = ["app.py", "index.html", "script.js"]
    crud_feedback = check_frontend_crud_completeness(candidate, files, plan)
    assert crud_feedback
    assert any("update" in item.lower() for item in crud_feedback)

    update = integration_check_node(
        {"workspace_path": str(workspace), "plan": plan}
    )
    assert update["integration_check_passed"] is False
    assert any(
        "device" in item.lower() or "user update" in item.lower()
        for item in update["integration_feedback"]
    )
