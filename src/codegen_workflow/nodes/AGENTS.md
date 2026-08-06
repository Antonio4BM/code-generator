## Overview

The nodes of the graph should be:
    * planner
    * dispatcher
    * coder
    * syntax_check
    * validation
    * integration_check
    * reviewer
    * human gates

The planner should use the user's input to transform it to a plan that will contain the epics, stories and tasks.
The dispatcher should use the planner plan on the defined state to execute the coder node for each tasks that the planner made.
The coder node should be unique but can be executed according to the dispatcher task.
The syntax check node should be a deterministic check. In case the syntax check fails, return to dispatcher to improve the dispatcher's prompt.
The syntax check node should be able to send a feedback defined on the state to improve the prompt of the diapatcher.
The validation node should compare the coder's created and modified files for the current task against the task description and acceptance criteria. In case validation fails, return to dispatcher with validation feedback. When validation passes, return to dispatcher to continue with the next task.
The integration check node should make an heuristic and deteministic check only after all tasks have passed syntax check and validation. In case the integration check fails, return to dispatcher to improve the dispatcher's prompt.
The integration check node should be able to send a feedback defined on the state to improve the prompt of the diapatcher.
The reviewer should the strucural changes on the plan_diff.

## Stack

The language use for this code is python on version 3.12.
The framework to use is LangGraph.

## Style
All the methods should me comment using docstrings using google's style.

## Boundaries

The coder should be just one node that the dispatcher can execute on every tasks the planner made.
The prompt for coder should be specified by the task the dispatcher sends.
The planner prompt should emphasize to create a task to make a integration tasks for a split app of frontend and backend.
The planner prompt should make a documentation task that will redact the overview, requirements and how to run on a readme file.
