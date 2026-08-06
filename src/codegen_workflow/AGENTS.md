## Overview

The codegen flow is the complete system that integrates the API, nodes, schemas, graph, state, revision, workspace, tools and routing.

## Porject structure

├── api
├── graph.py
├── __init__.py
├── llm.py
├── nodes
├── packaging.py
├── revision.py
├── routing.py
├── schemas
├── state.py
├── tools
└── workspace.py

## State

The state should be defined with syntax, validation, and integration check flags in order to determine if the stage was completed sucessfully.
There should be defined a property called feedback for syntax, validation, and integration, in case the graph needs to route from these nodes to the dispatcher.
``iteration`` increments only when a full task queue finishes (not on per-task check retries). ``check_retry_count`` bounds syntax/validation/integration retries for the active task.

## Routing

The routes should be planner -> dispatcher -> coder -> syntax check -> validation -> dispatcher (next task) -> integration check (only after all tasks pass) -> reviewer -> human gate.
In case the syntax check, validation, or integration check fail return to dispatcher.
In case the human gate request_changes option was selected return to planner.

## Stack

The language use for this code is python on version 3.12.

## Style

All the methods should me comment using docstrings using google's style.
