from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda

from agents_overall.graph import build_graph, run_agent


@pytest.mark.parametrize(
    ("goal", "expected_action", "expected_arguments"),
    [
        (
            "Вычисли 125 умножить на 8",
            "calculator",
            {"operation": "multiply", "a": 125, "b": 8},
        ),
        (
            "Прочитай документ tariffs.txt",
            "read_local_file",
            {"filename": "tariffs.txt"},
        ),
        (
            "Найди стоимость Premium",
            "text_search",
            {"query": "Premium", "max_results": 5},
        ),
    ],
)
def test_agent_graph(
    goal: str,
    expected_action: str,
    expected_arguments: dict[str, Any],
) -> None:
    def mock_decision(messages: list[BaseMessage]) -> dict[str, Any]:
        return {
            "raw": AIMessage(content="Mock decision"),
            "parsed": {
                "action": expected_action,
                "description": "Test action",
                "arguments": expected_arguments,
            },
            "parsing_error": None,
        }

    decision_model = RunnableLambda(mock_decision)
    graph = build_graph(decision_model)

    result = run_agent(graph, goal)

    assert result.goal == goal
    assert result.current_step == 1
    assert result.max_steps == 5
    assert len(result.messages) == 2
    assert result.next_action is not None
    assert result.next_action.action == expected_action
    assert result.next_action.arguments is not None
    assert result.next_action.arguments.model_dump() == expected_arguments

    assert result.observation is not None
    assert result.observation.tool_name == expected_action

    observation = result.observation.result

    if expected_action == "calculator":
        assert observation["result"] == 1000.0

    elif expected_action == "read_local_file":
        assert observation["filename"] == "tariffs.txt"
        assert "1500" in observation["content"]

    elif expected_action == "text_search":
        assert len(observation["matches"]) == 2

    assert result.final_answer is None
