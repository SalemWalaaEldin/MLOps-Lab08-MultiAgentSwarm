# Lab 8 — Researcher -> Writer -> Critic Multi-Agent Swarm

A local **LangGraph** multi-agent system built for the **MLOps Lab 8** assignment (*Slide 14: Design and Build a Specialist Swarm*). It runs completely locally using **Ollama** (`qwen3:4b` for agent reasoning + `nomic-embed-text` for semantic retrieval over `knowledge_base/`).

## Assignment Requirements Checklist

| Requirement (Slide 14) | How It Is Implemented |
|---|---|
| **Team (≥2 specialized agents)** | Three specialists: **Researcher** (`temp=0.0`, KB tool calling), **Writer** (`temp=0.4`, structured drafting & revision), and **Critic** (`temp=0.0`, deterministic audit + LLM rubric). |
| **Coordination (Supervisor / Router)** | Deterministic `supervisor_node` inspects shared state and routes work between `Researcher`, `Writer`, `Critic`, and `END` (`FINISH`) while enforcing `max_revisions`. |
| **State & Memory (Checkpointer)** | `ResearchSwarmState` (`TypedDict` with `add_messages` reducer) persisted via LangGraph's `MemorySaver` checkpointer keyed by `thread_id`. Optional `--hitl` mode enables `interrupt_before=["Critic"]`. |
| **Conditional Edge / Loop** | `Supervisor` uses `add_conditional_edges(...)` to loop back to `Writer` on `needs_revision`, back to `Researcher` on `needs_research`, or exit to `END` when `approved` or `max_revisions` is reached. |

## Deliverables

- **Source code:**
  - [state.py](state.py) — Shared `ResearchSwarmState` schema
  - [tools.py](tools.py) — Grounded KB tools (`list_documents`, `search_documents`, `read_document`) using `nomic-embed-text` semantic search (with keyword fallback) + deterministic `audit_draft_metrics`
  - [nodes.py](nodes.py) — `supervisor_node`, `researcher_node`, `writer_node`, `critic_node`
  - [graph.py](graph.py) — `StateGraph` wiring, conditional edges, `MemorySaver`, diagram export
  - [main.py](main.py) — CLI runner (`--topic`, `--max-revisions`, `--hitl`, `--thread-id`, `--diagram-only`)
  - [render_diagram.py](render_diagram.py) — Offline PNG architecture diagram generator
  - [knowledge_base/](knowledge_base/) — 4 markdown reference documents used for grounded research
- **Architecture diagram:**
  - [outputs/architecture.png](outputs/architecture.png)
  - [outputs/diagram.mmd](outputs/diagram.mmd) (Mermaid source exported directly from `graph.get_graph().draw_mermaid()`)
- **Successful run log & final report:**
  - [outputs/run_log.txt](outputs/run_log.txt) — Full trace of `lab8-swarm-run-2` showing tool calls, Critic requesting revision on Draft v1, conditional loop back to Writer, Draft v2 incorporating feedback, and Critic approving with 5/5 scores (13 checkpointer snapshots).
  - [outputs/final_report.md](outputs/final_report.md) — Approved final technical brief.

![Multi-Agent Swarm Architecture](outputs/architecture.png)

## Verified Run Summary (`lab8-swarm-run-2`)

```
Supervisor -> Researcher -> Supervisor -> Writer (Draft v1) -> Supervisor -> Critic (NEEDS_REVISION)
           -> Supervisor -> Writer (Draft v2) -> Supervisor -> Critic (APPROVED, 5/5) -> Supervisor -> FINISH
```

- **Tool calls executed by Researcher:** `search_documents(top_k=4)`, `read_document('04_local_llm_deployment.md')`, `read_document('02_agent_architectures.md')`
- **Final status:** `approved`
- **Total drafts:** `2` (initial draft + 1 revision triggered by conditional edge)
- **Research passes:** `1`
- **Sources collected:** `['01_mlops_lifecycle.md', '02_agent_architectures.md', '04_local_llm_deployment.md']`
- **Critic scores:** `{'accuracy': 5, 'completeness': 5, 'clarity': 5, 'citations': 5}`
- **Checkpointer snapshots recorded:** `13`

## How to Run

From `Lab08/MultiAgentSwarm/` using the newly created Python 3.13 `.venv` (with Ollama running locally):

```powershell
# Start Ollama (in a separate terminal if not already running)
ollama serve

# Run the swarm with default topic
..\.venv\Scripts\python.exe main.py

# Run with a custom topic and Human-in-the-Loop pause before Critic
..\.venv\Scripts\python.exe main.py --topic "Your topic here" --max-revisions 2 --hitl --thread-id my-run-1

# Regenerate Mermaid source diagram only
..\.venv\Scripts\python.exe main.py --diagram-only

# Regenerate offline PNG diagram (using Python with matplotlib installed)
python render_diagram.py
```

## Notes on Environment Fixes
- The bundled `Lab08/venv` pointed to a missing MSYS2 Python path (`C:\msys64\mingw64\bin\python.exe`), so a fresh Python 3.13 environment was created at `Lab08/.venv` with `langchain 1.7.1`, `langgraph 1.3.6`, `langchain_ollama 1.2.0`, and `langchain_community 0.4.2`.
- Local `qwen3:4b` sometimes emits thinking text ending in an orphaned `</think>` tag even with `reasoning=False`; `_strip_thinking()` in `nodes.py` handles both `<think>...</think>` and orphaned `</think>` blocks cleanly.
