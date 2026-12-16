from typing import Any, Protocol

from langchain_core.messages import SystemMessage
from langchain_core.runnables import Runnable

from agents_overall.prompts import DECIDE_ACTION_PROMPT
from agents_overall.schemas import AgentState, NextAction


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
