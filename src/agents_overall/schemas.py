from typing import Annotated, Any, Literal, Self

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    model_validator,
)

CalculatorOperation = Literal[
    "add",
    "subtract",
    "multiply",
    "divide",
]


class CalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: CalculatorOperation
    a: FiniteFloat
    b: FiniteFloat


class CalculatorOutput(BaseModel):
    result: FiniteFloat


NonEmptyString = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class ReadFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: NonEmptyString


class ReadFileOutput(BaseModel):
    filename: str
    content: str


class TextSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: NonEmptyString
    max_results: int = Field(default=5, ge=1, le=20)


class SearchMatch(BaseModel):
    filename: str
    line_number: int
    text: str


class TextSearchOutput(BaseModel):
    query: str
    matches: list[SearchMatch]


class NextAction(BaseModel):
    action: Literal[
        "calculator",
        "read_local_file",
        "text_search",
        "clarify",
    ]
    description: str
    arguments: CalculatorInput | ReadFileInput | TextSearchInput | None

    @model_validator(mode="after")
    def validate_arguments(self) -> Self:
        expected_schema = {
            "calculator": CalculatorInput,
            "read_local_file": ReadFileInput,
            "text_search": TextSearchInput,
            "clarify": type(None),
        }[self.action]

        if not isinstance(self.arguments, expected_schema):
            raise ValueError(f"Invalid arguments for action: {self.action}")  # noqa: TRY004

        return self


class ToolObservation(BaseModel):
    tool_name: str
    result: dict[str, Any]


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
    observation: ToolObservation | None = None
