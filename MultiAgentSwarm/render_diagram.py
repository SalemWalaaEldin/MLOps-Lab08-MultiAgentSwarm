"""Generate a crisp local PNG architecture diagram of the LangGraph swarm.

Used as a reliable offline alternative when mermaid.ink is unreachable.
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = Path(__file__).resolve().parent / "outputs" / "architecture.png"


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#f2f0ff", edgecolor="#6c5ce7",
             lw=1.8, radius=0.18, title_size=11, sub_size=8.5, text_color="#1f2328",
             linestyle="solid"):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x, y + h * 0.14, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=text_color, zorder=4)
        ax.text(x, y - h * 0.20, subtitle, ha="center", va="center", fontsize=sub_size,
                color="#4a4e69", zorder=4)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=text_color, zorder=4)


def draw_arrow(ax, p1, p2, color="#2f3542", ls="-", lw=1.6, rad=0.0, label="",
               label_pos=None, label_color=None, label_size=8.0, zorder=2):
    arrow = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linestyle=ls,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arrow)
    if label and label_pos is not None:
        ax.text(
            label_pos[0], label_pos[1], label,
            ha="center", va="center",
            fontsize=label_size,
            color=label_color or color,
            fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=5,
        )


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(-0.5, 11.5)
    ax.set_ylim(-0.3, 7.6)
    ax.axis("off")

    # Title
    ax.text(5.5, 7.22, "Researcher -> Writer -> Critic Multi-Agent Swarm (LangGraph)",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color="#1f2328")
    ax.text(5.5, 6.84, "Local Ollama: qwen3:4b (agents) + nomic-embed-text (semantic KB search)  |  MemorySaver Checkpointer",
            ha="center", va="center", fontsize=9.3, color="#57606a")

    # Shared state / checkpointer panel on bottom
    draw_box(
        ax, 5.5, 0.42, 10.1, 0.90,
        "Shared State (ResearchSwarmState) + MemorySaver Checkpointer",
        "topic | research_notes | sources_used | draft | revision_count / max_revisions | review_status | critique | critique_scores | next_step",
        facecolor="#f6f8fa", edgecolor="#8c959f", lw=1.3, radius=0.15,
        title_size=10.2, sub_size=7.9, linestyle="--",
    )

    # Nodes
    draw_box(ax, 5.5, 6.08, 2.0, 0.62, "__start__", facecolor="#ffffff",
             edgecolor="#6c5ce7", lw=1.8, radius=0.30, title_size=10.5)

    draw_box(ax, 5.5, 4.55, 3.2, 1.02, "Supervisor / Router",
             "Deterministic routing via next_step\n(prevents hallucinations & infinite loops)",
             facecolor="#e8e4ff", edgecolor="#5b4bc4", lw=2.2, radius=0.20,
             title_size=11.5, sub_size=8.2)

    draw_box(ax, 1.65, 2.45, 2.75, 1.15, "Researcher",
             "qwen3:4b (temp=0.0)\nGrounded KB research\n& citation extraction",
             facecolor="#f2f0ff", edgecolor="#6c5ce7", lw=1.8, radius=0.18,
             title_size=11.2, sub_size=8.1)

    draw_box(ax, 5.15, 2.45, 2.55, 1.15, "Writer",
             "qwen3:4b (temp=0.4)\nStructured draft & revisions\nusing inline [source.md] cites",
             facecolor="#f2f0ff", edgecolor="#6c5ce7", lw=1.8, radius=0.18,
             title_size=11.2, sub_size=8.1)

    draw_box(ax, 8.35, 2.45, 2.55, 1.15, "Critic",
             "qwen3:4b (temp=0.0)\nDeterministic audit + LLM rubric\n(interrupt_before when --hitl)",
             facecolor="#f2f0ff", edgecolor="#6c5ce7", lw=1.8, radius=0.18,
             title_size=11.2, sub_size=8.1)

    draw_box(ax, 10.15, 4.55, 1.65, 0.72, "__end__",
             facecolor="#bfb6fc", edgecolor="#5b4bc4", lw=2.0, radius=0.33,
             title_size=10.8)

    # Local KB / Tools box under-left connected to Researcher
    draw_box(ax, 1.65, 1.38, 2.75, 0.56,
             "KB Tools: list | search | read",
             facecolor="#eefaf6", edgecolor="#2a9d8f", lw=1.4, radius=0.12,
             title_size=8.2, text_color="#1d5f57")

    # Edges: START -> Supervisor
    draw_arrow(ax, (5.5, 5.75), (5.5, 5.08), color="#2f3542", lw=1.9)

    # Researcher <-> Tools
    draw_arrow(ax, (1.50, 1.86), (1.50, 1.67), color="#2a9d8f", lw=1.3)
    draw_arrow(ax, (1.80, 1.67), (1.80, 1.86), color="#2a9d8f", lw=1.3)

    # Supervisor -> Researcher (conditional)
    draw_arrow(ax, (3.92, 4.30), (1.85, 3.04), color="#5b4bc4", ls="--", lw=1.8, rad=0.16,
               label="next_step: Researcher", label_pos=(2.35, 3.92), label_color="#5b4bc4")
    # Researcher -> Supervisor (solid return)
    draw_arrow(ax, (2.30, 3.04), (4.20, 4.02), color="#2f3542", lw=1.6, rad=0.12,
               label="notes + sources", label_pos=(3.52, 3.38), label_color="#2f3542", label_size=7.6)

    # Supervisor -> Writer (conditional)
    draw_arrow(ax, (5.05, 4.02), (4.90, 3.05), color="#5b4bc4", ls="--", lw=1.8, rad=0.08,
               label="next_step: Writer\n(initial or revision)", label_pos=(4.62, 3.60),
               label_color="#5b4bc4", label_size=7.4)
    # Writer -> Supervisor (solid return)
    draw_arrow(ax, (5.45, 3.05), (5.60, 4.02), color="#2f3542", lw=1.6, rad=0.08,
               label="draft vN", label_pos=(5.88, 3.55), label_color="#2f3542", label_size=7.6)

    # Supervisor -> Critic (conditional)
    draw_arrow(ax, (6.55, 4.02), (8.05, 3.05), color="#5b4bc4", ls="--", lw=1.8, rad=-0.10,
               label="next_step: Critic", label_pos=(6.85, 3.38), label_color="#5b4bc4", label_size=7.5)
    # Critic -> Supervisor (solid return)
    draw_arrow(ax, (8.55, 3.05), (7.10, 4.22), color="#d63031", lw=1.6, rad=0.18,
               label="verdict:\napproved | needs_revision\n| needs_research",
               label_pos=(8.80, 3.72), label_color="#b02a37", label_size=7.2)

    # Supervisor -> END (FINISH)
    draw_arrow(ax, (7.12, 4.55), (9.30, 4.55), color="#198754", ls="--", lw=2.0,
               label="FINISH\n(approved or max_revisions)", label_pos=(8.22, 4.92),
               label_color="#146c43", label_size=7.8)

    # Legend
    legend_y = 6.20
    ax.plot([0.35, 0.85], [legend_y, legend_y], color="#5b4bc4", linestyle="--", lw=1.8)
    ax.text(0.95, legend_y, "Conditional edge", va="center", fontsize=8.1, color="#333")
    ax.plot([0.35, 0.85], [legend_y - 0.30, legend_y - 0.30], color="#2f3542", linestyle="-", lw=1.6)
    ax.text(0.95, legend_y - 0.30, "Return / fixed edge", va="center", fontsize=8.1, color="#333")
    ax.plot([0.35, 0.85], [legend_y - 0.60, legend_y - 0.60], color="#d63031", linestyle="-", lw=1.6)
    ax.text(0.95, legend_y - 0.60, "Review feedback loop", va="center", fontsize=8.1, color="#333")

    plt.tight_layout()
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved diagram to: {OUT_PATH}")


if __name__ == "__main__":
    main()
