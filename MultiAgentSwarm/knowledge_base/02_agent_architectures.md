# AI Agent Architectures: From Chains to Multi-Agent Swarms

## Why Standard LLMs Need Agent Wrappers
Standalone large language models suffer from three practical limitations: they are **isolated** from private data and live tools, **passive** because they only emit text rather than executing actions, and **forgetful** without explicit memory management across turns.

## Three Evolutionary Levels

### Level 1: Linear Chains and ReAct Agents
Linear pipelines (such as LangChain LCEL chains) pass inputs through a fixed sequence: `prompt -> model -> parser`. ReAct agents add a **Reason -> Act -> Observe -> Repeat** loop around tool calls (for example, querying a SQLite database). While effective for simple sequential tasks, high-level wrappers behave like rigid directed graphs and offer limited control over complex branching, recovery, or explicit state schemas.

### Level 2: Stateful Graphs (LangGraph)
Stateful graph frameworks model execution as an explicit **state machine** built from three primitives:
- **State:** A shared typed schema passed through every node, often using reducers such as `add_messages` to merge updates safely.
- **Nodes:** Python functions that read the current state, perform LLM or tool work, and return partial state updates.
- **Edges and Conditional Edges:** Control-flow paths that support loops, retries, and dynamic branching based on state contents.

Adding a **checkpointer** (in-memory `MemorySaver`, SQLite, or Postgres) persists snapshots after each node step under a `thread_id`, enabling multi-turn resilience, time-travel debugging, and **human-in-the-loop (HITL)** interrupts via `interrupt_before` or `interrupt_after`.

### Level 3: Multi-Agent Specialist Swarms
A single monolithic agent asked to plan, research, write, and critique in one prompt suffers from **context switching**, prompt bloat, and poor cost-efficiency. Multi-agent swarms divide work among focused specialists:
- **Supervisor / Router:** Inspects shared state and routes work to the next specialist or terminates the workflow.
- **Domain Specialists:** Narrowly scoped roles (such as Researcher, Writer, Developer, QA Engineer, or Critic), each given only the tools, prompt instructions, and model temperature suited to its job.
- **Bounded Collaboration Loops:** Iterative draft-and-review or code-and-test cycles capped by a maximum iteration counter prevent infinite loops while improving final quality.
