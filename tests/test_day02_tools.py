from pathlib import Path

import pytest
from pydantic import ValidationError

import agents_overall.tools as agent_tools
from agents_overall.schemas import CalculatorOperation
from agents_overall.tools import calculator, read_local_file, text_search


@pytest.mark.parametrize(
    ("operation", "a", "b", "expected"),
    [
        ("add", 10, 5, 15),
        ("subtract", 10, 5, 5),
        ("multiply", 125, 8, 1000),
        ("divide", 20, 4, 5),
        ("multiply", -5, 3, -15),
        ("add", 2.5, 3.5, 6),
    ],
)
def test_calculator(
    operation: CalculatorOperation,
    a: float,
    b: float,
    expected: float,
) -> None:
    result = calculator.invoke(
        {
            "operation": operation,
            "a": a,
            "b": b,
        }
    )

    assert result["result"] == pytest.approx(expected)


def test_calculator_division_by_zero() -> None:
    with pytest.raises(ValueError, match="Cannot divide by zero"):
        calculator.invoke(
            {
                "operation": "divide",
                "a": 10,
                "b": 0,
            }
        )


def test_calculator_invalid_operation() -> None:
    with pytest.raises(ValidationError):
        calculator.invoke(
            {
                "operation": "unknown",
                "a": 10,
                "b": 5,
            }
        )


@pytest.fixture
def document_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    (tmp_path / "tariffs.txt").write_text(
        "Basic: 500\nPremium: 1500",
        encoding="utf-8",
    )

    (tmp_path / "support.txt").write_text(
        "Premium priority support",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        agent_tools,
        "KNOWLEDGE_BASE_DIR",
        tmp_path,
    )

    return tmp_path


def test_read_local_file(document_dir: Path) -> None:
    result = read_local_file.invoke({"filename": "tariffs.txt"})

    assert result["filename"] == "tariffs.txt"
    assert "Premium: 1500" in result["content"]


def test_read_missing_file(document_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_local_file.invoke({"filename": "missing.txt"})


def test_read_path_traversal(document_dir: Path) -> None:
    with pytest.raises(ValueError):
        read_local_file.invoke({"filename": "../secret.txt"})


def test_text_search(document_dir: Path) -> None:
    result = text_search.invoke({"query": "premium"})

    assert len(result["matches"]) == 2

    filenames = {match["filename"] for match in result["matches"]}

    assert filenames == {"tariffs.txt", "support.txt"}


def test_text_search_no_matches(document_dir: Path) -> None:
    result = text_search.invoke({"query": "unknown"})

    assert result["matches"] == []


def test_text_search_limit(document_dir: Path) -> None:
    result = text_search.invoke({"query": "Premium", "max_results": 1})

    assert len(result["matches"]) == 1


def test_text_search_empty_query(document_dir: Path) -> None:
    with pytest.raises(ValidationError):
        text_search.invoke({"query": " "})
