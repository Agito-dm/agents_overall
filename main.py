import argparse

from agents_overall.graph import build_graph, run_agent
from agents_overall.llm import create_decision_model, create_llm
from agents_overall.settings import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Educational AI task execution agent",
    )
    parser.add_argument("--goal", required=True)
    args = parser.parse_args()

    settings = get_settings()
    llm = create_llm(settings)
    decision_model = create_decision_model(llm)
    graph = build_graph(decision_model)

    result = run_agent(graph, args.goal)

    print(f"Goal: {result.goal}")
    print(f"Step: {result.current_step}/{result.max_steps}")
    print(f"Messages: {len(result.messages)}")

    if result.next_action is not None:
        print(f"Next action: {result.next_action.action}")
        print(f"Description: {result.next_action.description}")

    print(f"Final answer: {result.final_answer}")


if __name__ == "__main__":
    main()
