# Observability, Evaluation, and Guardrails for LLM Agents

## Why Agent Evaluation Is Harder Than Classic Unit Testing
Deterministic software produces identical outputs for identical inputs. LLM-based agents are stochastic, call external tools across multiple steps, and can fail subtly even when no Python exception is raised. Evaluation therefore needs to cover both **final outcomes** and **intermediate trajectories**.

## Core Evaluation Dimensions
1. **Groundedness / Faithfulness:** Are factual claims supported by retrieved tool outputs or source documents rather than hallucinated?
2. **Task Completeness:** Did the agent address every constraint and question requested by the user?
3. **Tool-Use Accuracy:** Did the agent select the right tools with valid arguments, handle errors gracefully, and avoid redundant loops?
4. **Format and Structure Compliance:** Does the final output satisfy structural rules (headings, word-count limits, JSON schema, or citation requirements)?
5. **Efficiency and Cost:** Track step count, token usage, latency per node, and retry frequency.

## Hybrid Verification Strategy
Production teams combine two complementary checks:
- **Deterministic checks:** Fast, reliable rules written in code (schema validation, SQL read-only enforcement, citation existence checks, word counts, and safe code execution sandboxes).
- **LLM-as-a-Judge critics:** Rubric-guided evaluations assessing nuance, coherence, tone, and logical correctness where rigid regex rules fall short.

Combining deterministic gates with an LLM critic prevents a lenient judge model from approving outputs that miss mandatory requirements.

## Essential Operational Guardrails
- **Iteration caps:** Enforce `max_revisions` or recursion limits so cyclic graphs always terminate.
- **Read-only defaults:** Restrict database tools to `SELECT` queries and block destructive shell commands.
- **Human-in-the-loop checkpoints:** Pause before high-impact actions (sending emails, running untested code, or publishing reports) using graph interrupts.
- **Structured execution logs:** Record node transitions, routing decisions, tool inputs/outputs, and review scores for post-mortem debugging.
