from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda

from agents_overall.graph import build_graph, run_agent


@pytest.mark.parametrize(
    ("goal", "expected_action"),
    [
        ("Вычисли 125 умножить на 8", "calculator"),
        ("Прочитай документ tariffs.txt", "read_local_file"),
        ("Найди стоимость Premium", "text_search"),
    ],
)
def test_agent_graph(goal: str, expected_action: str) -> None:
    def mock_decision(messages: list[BaseMessage]) -> dict[str, Any]:
        return {
            "raw": AIMessage(content="Mock decision"),
            "parsed": {
                "action": expected_action,
                "description": "Test action",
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
    assert result.final_answer is None
