# Agents Overall

Educational AI agent built with LangChain, LangGraph, LangSmith and Gemini.

## Project status

- [x] Day 1 — Agent skeleton and graph state
- [x] Day 2 - Tools and tool execution
- [ ] Day 3 — Planning and graph orchestration
- [ ] Day 4 — State and working memory
- [ ] Day 5 — Guardrails and stopping logic
- [ ] Day 6 — LangSmith tracing and observability
- [ ] Day 7 — Final integration

## Installation

```powershell
conda create -n agents_overall python=3.12 -y
conda activate agents_overall
python -m pip install -e ".[dev]"
```

Create a `.env` file from `.env.example` and configure your Gemini API key.

## Usage

```powershell
python main.py --goal "Calculate 125 multiplied by 8"
```

## Current architecture

START → decide_action → execute_tool → END

The agent receives a goal, selects a tool with structured
arguments, executes it and stores the observation in the graph state.

Available tools:
- calculator
- read_local_file
- text_search

Multi-step execution is not implemented yet.

## Quality checks

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest -v
```
