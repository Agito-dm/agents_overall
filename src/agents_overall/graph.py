from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents_overall.nodes import create_decide_action_node, execute_tool
from agents_overall.schemas import AgentState


def build_graph(decision_model: Runnable) -> CompiledStateGraph:
    builder = StateGraph(AgentState)

    builder.add_node(
        "decide_action",
        create_decide_action_node(decision_model),
    )

    builder.add_node("execute_tool", execute_tool)

    builder.add_edge(START, "decide_action")
    builder.add_edge("decide_action", "execute_tool")
    builder.add_edge("execute_tool", END)

    return builder.compile()


def run_agent(
    graph: CompiledStateGraph,
    goal: str,
    max_steps: int = 5,
) -> AgentState:
    initial_state = AgentState(
        goal=goal,
        messages=[HumanMessage(content=goal.strip())],
        max_steps=max_steps,
    )

    result = graph.invoke(dict(initial_state))

    return AgentState.model_validate(result)
