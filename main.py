import argparse
import logging

from agents_overall.graph import build_graph, run_agent
from agents_overall.llm import create_decision_model, create_llm
from agents_overall.settings import get_settings


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
    )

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

        arguments = result.next_action.arguments

        if arguments is not None:
            print(f"Arguments: {arguments.model_dump()}")

    print(f"Final answer: {result.final_answer}")

    if result.observation is not None:
        print(f"Observation: {result.observation.result}")


if __name__ == "__main__":
    main()
