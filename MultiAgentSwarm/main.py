"""CLI entry point to run the Researcher-Writer-Critic LangGraph swarm."""

import argparse
from datetime import datetime
from pathlib import Path
from typing import List

from langchain_core.messages import HumanMessage

from graph import build_swarm_graph, save_architecture_diagram

DEFAULT_TOPIC = (
    "Explain how MLOps teams evolve from linear LLM chains to stateful LangGraph "
    "multi-agent swarms, including observability, evaluation, and local Ollama deployment."
)
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def _format_step_banner(node_name: str, step_num: int) -> str:
    return f"\n{'=' * 72}\n[Step {step_num}] Node: {node_name}\n{'=' * 72}"


def run_swarm(
    topic: str,
    max_revisions: int = 2,
    hitl: bool = False,
    thread_id: str = "lab8-swarm-run-1",
    log_path: Path | None = None,
    report_path: Path | None = None,
) -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if log_path is None:
        log_path = OUTPUT_DIR / "run_log.txt"
    if report_path is None:
        report_path = OUTPUT_DIR / "final_report.md"

    graph = build_swarm_graph(hitl=hitl)
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}

    lines: List[str] = []

    def emit(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    emit("=== MLOps Lab 8: Researcher -> Writer -> Critic Multi-Agent Swarm ===")
    emit(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")
    emit(f"Thread ID (checkpointer): {thread_id}")
    emit(f"HITL interrupt before Critic: {hitl}")
    emit(f"Max revisions: {max_revisions}")
    emit(f"Topic: {topic}")

    initial_input = {
        "messages": [HumanMessage(content=topic, name="User")],
        "topic": topic,
        "research_query": topic,
        "research_notes": "",
        "sources_used": [],
        "draft": "",
        "revision_count": 0,
        "max_revisions": max_revisions,
        "research_count": 0,
        "review_status": "pending",
        "critique": "",
        "critique_scores": {},
        "next_step": "",
    }

    current_input = initial_input
    step_num = 0
    final_state = None

    while True:
        for update in graph.stream(current_input, config=config, stream_mode="updates"):
            for node_name, node_output in update.items():
                step_num += 1
                emit(_format_step_banner(node_name, step_num))
                if isinstance(node_output, dict) and "messages" in node_output:
                    for msg in node_output["messages"]:
                        emit(msg.content)

        snapshot = graph.get_state(config)
        final_state = snapshot.values

        if snapshot.next:
            emit(f"\n--- Paused before {list(snapshot.next)} (Human-in-the-Loop checkpoint) ---")
            decision = input("Proceed to Critic review? (yes/no): ").strip().lower()
            if decision == "yes":
                current_input = None
                continue
            emit("Execution stopped by human reviewer.")
            break
        break

    # Save checkpoint summary for persistence verification
    history_len = len(list(graph.get_state_history(config)))
    emit(f"\n{'=' * 72}")
    emit("WORKFLOW COMPLETE")
    emit(f"Final status: {final_state.get('review_status')}")
    emit(f"Total revisions drafted: {final_state.get('revision_count')}")
    emit(f"Research passes: {final_state.get('research_count')}")
    emit(f"Sources used: {final_state.get('sources_used')}")
    emit(f"Critic scores: {final_state.get('critique_scores')}")
    emit(f"Checkpointer snapshots recorded for thread '{thread_id}': {history_len}")
    emit(f"{'=' * 72}")

    final_draft = final_state.get("draft", "")
    if final_draft:
        report_path.write_text(final_draft + "\n", encoding="utf-8")
        emit(f"\nFinal report saved to: {report_path}")

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Run log saved to: {log_path}", flush=True)
    return final_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph Researcher-Writer-Critic Swarm.")
    parser.add_argument("--topic", type=str, default=DEFAULT_TOPIC, help="Research topic for the swarm.")
    parser.add_argument("--max-revisions", type=int, default=2, help="Maximum revision cycles after initial draft.")
    parser.add_argument("--hitl", action="store_true", help="Pause for human approval before Critic runs.")
    parser.add_argument("--thread-id", type=str, default="lab8-swarm-run-1", help="Checkpointer thread ID.")
    parser.add_argument("--diagram-only", action="store_true", help="Only generate the architecture diagram and exit.")
    args = parser.parse_args()

    if args.diagram_only:
        info = save_architecture_diagram(OUTPUT_DIR, hitl=args.hitl)
        print(f"Mermaid diagram saved to: {info['mmd_path']}")
        if info["png_path"]:
            print(f"PNG diagram saved to: {info['png_path']}")
        else:
            print(f"PNG rendering skipped/failed: {info['png_error']}")
        return

    save_architecture_diagram(OUTPUT_DIR, hitl=args.hitl)
    run_swarm(
        topic=args.topic,
        max_revisions=args.max_revisions,
        hitl=args.hitl,
        thread_id=args.thread_id,
    )


if __name__ == "__main__":
    main()
