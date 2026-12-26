import pytest
from pydantic import ValidationError

from agents_overall.schemas import NextAction


def test_action_argument_mismatch() -> None:
    with pytest.raises(ValidationError):
        NextAction.model_validate(
            {
                "action": "calculator",
                "description": "Calculate result",
                "arguments": {"filename": "tariffs.txt"},
            }
        )


def test_clarify_without_arguments() -> None:
    result = NextAction.model_validate(
        {
            "action": "clarify",
            "description": "Request missing information",
            "arguments": None,
        }
    )

    assert result.arguments is None
