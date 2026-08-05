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

The state should be defined with syntax and integration check flags in order to determine if the stage was completed sucessfully.
There should be defined a property called feedback for both syntax and integration, in case the graph needs to route from these nodes to the dispatcher.

## Routing

The routes should be planner -> dispatcher -> coder -> syntax check -> integration check -> reviewer -> human gate.
In case the syntax check or integration check fail return to dipacther.
In case the human gate request_changes option was selected return to planner.

## Stack

The language use for this code is python on version 3.12.

## Style

All the methods should me comment using docstrings using google's style.
