"""LangGraph construction for the Researcher-Writer-Critic multi-agent swarm."""

from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from nodes import critic_node, researcher_node, supervisor_node, writer_node
from state import ResearchSwarmState


def build_swarm_graph(hitl: bool = False):
    """Build and compile the multi-agent StateGraph with MemorySaver checkpointer."""
    workflow = StateGraph(ResearchSwarmState)

    # Nodes
    workflow.add_node("Supervisor", supervisor_node)
    workflow.add_node("Researcher", researcher_node)
    workflow.add_node("Writer", writer_node)
    workflow.add_node("Critic", critic_node)

    # Entry & worker return edges (hub-and-spoke back to Supervisor)
    workflow.add_edge(START, "Supervisor")
    workflow.add_edge("Researcher", "Supervisor")
    workflow.add_edge("Writer", "Supervisor")
    workflow.add_edge("Critic", "Supervisor")

    # Conditional routing edge driven by Supervisor state
    workflow.add_conditional_edges(
        "Supervisor",
        lambda state: state["next_step"],
        {
            "Researcher": "Researcher",
            "Writer": "Writer",
            "Critic": "Critic",
            "FINISH": END,
        },
    )

    checkpointer = MemorySaver()
    interrupt_before = ["Critic"] if hitl else None
    return workflow.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


def save_architecture_diagram(output_dir: Path, hitl: bool = False) -> dict:
    """Save Mermaid source (.mmd) and rendered PNG (.png) of the compiled graph."""
    output_dir.mkdir(parents=True, exist_ok=True)
    graph = build_swarm_graph(hitl=hitl)
    drawable = graph.get_graph()

    mmd_path = output_dir / "diagram.mmd"
    mmd_text = drawable.draw_mermaid()
    mmd_path.write_text(mmd_text, encoding="utf-8")

    png_path = output_dir / "architecture.png"
    png_saved = False
    png_error = None
    try:
        png_bytes = drawable.draw_mermaid_png()
        png_path.write_bytes(png_bytes)
        png_saved = True
    except Exception as exc:
        png_error = str(exc)

    return {
        "mmd_path": mmd_path,
        "png_path": png_path if png_saved else None,
        "png_error": png_error,
    }
