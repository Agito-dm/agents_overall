from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, StringConstraints


class NextAction(BaseModel):
    action: Literal[
        "calculator",
        "read_local_file",
        "text_search",
        "clarify",
    ]
    description: str


class AgentState(BaseModel):
    goal: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1),
    ]
    messages: Annotated[
        list[AnyMessage],
        add_messages,
    ] = Field(default_factory=list)
    current_step: int = Field(default=0, ge=0)
    max_steps: int = Field(default=5, ge=1)
    next_action: NextAction | None = None
    final_answer: str | None = None
