import logging
from typing import Any, Protocol

from langchain_core.messages import SystemMessage
from langchain_core.runnables import Runnable

from agents_overall.prompts import DECIDE_ACTION_PROMPT
from agents_overall.schemas import AgentState, NextAction, ToolObservation
from agents_overall.tools import TOOL_REGISTRY

logger = logging.getLogger(__name__)


class DecisionNode(Protocol):
    def __call__(self, state: AgentState) -> dict[str, Any]: ...


def create_decide_action_node(
    decision_model: Runnable,
) -> DecisionNode:
    def decide_action(state: AgentState) -> dict[str, Any]:
        response = decision_model.invoke(
            [
                SystemMessage(content=DECIDE_ACTION_PROMPT),
                *state.messages,
            ]
        )

        if response["parsing_error"] is not None:
            raise ValueError("Failed to parse the agent decision") from response[
                "parsing_error"
            ]

        action = NextAction.model_validate(response["parsed"])

        return {
            "next_action": action,
            "current_step": state.current_step + 1,
            "messages": [response["raw"]],
        }

    return decide_action


def execute_tool(state: AgentState) -> dict[str, Any]:
    action = state.next_action

    if action is None:
        raise ValueError("Next action is missing")

    if action.action == "clarify":
        return {"observation": None}

    if action.arguments is None:
        raise ValueError("Tool arguments are missing")

    tool = TOOL_REGISTRY[action.action]
    arguments = action.arguments.model_dump()

    logger.info("Tool call: %s, arguments: %s", action.action, arguments)

    result = tool.invoke(arguments)

    observation = ToolObservation(
        tool_name=action.action,
        result=result,
    )

    logger.info("Tool result: %s", observation.result)

    return {"observation": observation}
