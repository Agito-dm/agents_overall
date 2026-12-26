from pathlib import Path

from langchain.tools import tool
from langchain_core.tools import BaseTool

from agents_overall.schemas import (
    CalculatorInput,
    CalculatorOperation,
    CalculatorOutput,
    ReadFileInput,
    ReadFileOutput,
    SearchMatch,
    TextSearchInput,
    TextSearchOutput,
)

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[2] / "knowledge_base"


@tool(args_schema=CalculatorInput)
def calculator(
    operation: CalculatorOperation,
    a: float,
    b: float,
) -> dict[str, float]:
    """Perform basic arithmetic operations on two numbers."""

    match operation:
        case "add":
            result = a + b
        case "subtract":
            result = a - b
        case "multiply":
            result = a * b
        case "divide":
            if b == 0:
                raise ValueError("Cannot divide by zero")
            result = a / b
        case _:
            raise ValueError(f"Unsupported operation: {operation}")

    output = CalculatorOutput(result=result)

    return output.model_dump()


def _resolve_document(filename: str) -> Path:
    root = KNOWLEDGE_BASE_DIR.resolve()

    if Path(filename).name != filename:
        raise ValueError("Only local document filenames are allowed")

    path = (root / filename).resolve()

    if path.parent != root:
        raise ValueError("Access outside knowledge base is forbidden")

    if path.suffix.lower() != ".txt":
        raise ValueError("Only TXT documents are supported")

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {filename}")

    return path


@tool(args_schema=ReadFileInput)
def read_local_file(filename: str) -> dict[str, str]:
    """Read a TXT document from the local knowledge base."""

    path = _resolve_document(filename)

    output = ReadFileOutput(
        filename=filename,
        content=path.read_text(encoding="utf-8"),
    )

    return output.model_dump()


@tool(args_schema=TextSearchInput)
def text_search(
    query: str,
    max_results: int = 5,
) -> dict[str, object]:
    """Search for text in local TXT documents."""

    matches: list[SearchMatch] = []
    normalized_query = query.casefold()

    for path in sorted(KNOWLEDGE_BASE_DIR.glob("*.txt")):
        if not path.is_file() or path.is_symlink():
            continue

        document = _resolve_document(path.name)
        content = document.read_text(encoding="utf-8")

        for line_number, line in enumerate(
            content.splitlines(),
            start=1,
        ):
            if normalized_query in line.casefold():
                matches.append(
                    SearchMatch(
                        filename=path.name,
                        line_number=line_number,
                        text=line,
                    )
                )

            if len(matches) >= max_results:
                break

        if len(matches) >= max_results:
            break

    output = TextSearchOutput(
        query=query,
        matches=matches,
    )

    return output.model_dump()


TOOL_REGISTRY: dict[str, BaseTool] = {
    "calculator": calculator,
    "read_local_file": read_local_file,
    "text_search": text_search,
}
