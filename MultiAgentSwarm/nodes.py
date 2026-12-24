"""Specialist agent nodes and deterministic Supervisor router for the swarm.

All specialist LLM agents run locally on Ollama (`qwen3:4b`) with role-specific
system prompts, tool bindings, and temperatures.
"""

import inspect
import json
import re
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

from state import ResearchSwarmState
from tools import (
    RESEARCH_TOOLS,
    audit_draft_metrics,
    get_available_filenames,
    search_kb_chunks,
)

MODEL_NAME = "qwen3:4b"
_SUPPORTS_REASONING_PARAM = "reasoning" in inspect.signature(ChatOllama.__init__).parameters


def _make_llm(temperature: float, num_ctx: int = 4096) -> ChatOllama:
    kwargs: Dict[str, Any] = {
        "model": MODEL_NAME,
        "temperature": temperature,
        "num_ctx": num_ctx,
    }
    if _SUPPORTS_REASONING_PARAM:
        kwargs["reasoning"] = False
    return ChatOllama(**kwargs)


llm_researcher = _make_llm(temperature=0.0).bind_tools(RESEARCH_TOOLS)
llm_writer = _make_llm(temperature=0.4)
llm_critic = _make_llm(temperature=0.0)

TOOL_MAP = {t.name: t for t in RESEARCH_TOOLS}


def _strip_thinking(text: str) -> str:
    """Remove any <think>...</think> blocks or orphaned preamble before </think>."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    return cleaned.strip()


def _extract_sources_from_text(text: str, valid_sources: List[str]) -> List[str]:
    return sorted({src for src in valid_sources if src in text})


def _parse_critic_json(raw: str) -> Dict[str, Any]:
    """Extract structured JSON critique from the Critic model output."""
    cleaned = _strip_thinking(raw)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    # Fallback heuristic if the LLM did not return strict JSON
    upper = cleaned.upper()
    if "NEEDS_RESEARCH" in upper:
        status = "needs_research"
    elif "APPROVED" in upper and "NEEDS_REVISION" not in upper and "REJECT" not in upper:
        status = "approved"
    else:
        status = "needs_revision"
    return {
        "status": status,
        "scores": {},
        "feedback": cleaned or "Please revise the draft to better satisfy all rubric criteria.",
    }


def supervisor_node(state: ResearchSwarmState) -> Dict[str, Any]:
    """Deterministic Supervisor / Router coordinating the specialist swarm."""
    messages = state.get("messages", [])
    last_name = messages[-1].name if messages else None
    revision_count = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)
    research_count = state.get("research_count", 0)
    review_status = state.get("review_status", "pending")

    if not last_name or last_name == "User":
        next_step = "Researcher"
        reason = "Starting workflow: assigning topic investigation to Researcher."
    elif last_name == "Researcher":
        next_step = "Writer"
        reason = "Research notes ready: assigning synthesis and drafting to Writer."
    elif last_name == "Writer":
        next_step = "Critic"
        reason = f"Draft v{revision_count} ready: assigning quality review to Critic."
    elif last_name == "Critic":
        if review_status == "approved":
            next_step = "FINISH"
            reason = "Critic APPROVED the draft. Completing workflow."
        elif review_status == "needs_research" and research_count < 2:
            next_step = "Researcher"
            reason = "Critic requested additional evidence: routing back to Researcher."
        elif revision_count <= max_revisions:
            next_step = "Writer"
            reason = (
                f"Critic requested revisions (status={review_status}, "
                f"revisions used={revision_count - 1}/{max_revisions}): routing back to Writer."
            )
        else:
            next_step = "FINISH"
            reason = (
                f"Maximum revisions ({max_revisions}) reached. "
                "Stopping loop and returning the latest draft."
            )
    else:
        next_step = "FINISH"
        reason = f"Unexpected last actor '{last_name}': terminating safely."

    msg = AIMessage(
        content=f"[Supervisor -> {next_step}] {reason}",
        name="Supervisor",
    )
    return {"messages": [msg], "next_step": next_step}


def researcher_node(state: ResearchSwarmState) -> Dict[str, Any]:
    """Researcher specialist: retrieves grounded evidence using local KB tools."""
    topic = state["topic"]
    query = state.get("research_query") or topic
    critique = state.get("critique", "")
    prior_notes = state.get("research_notes", "")
    valid_sources = get_available_filenames()
    research_count = state.get("research_count", 0) + 1

    system_prompt = (
        "You are a technical Researcher specialist.\n"
        "Use your tools (`list_documents`, `search_documents`, `read_document`) to gather "
        "accurate, grounded facts from the local knowledge base.\n"
        "Rules:\n"
        "1. First call `search_documents` with `top_k=4` so you cover every relevant document.\n"
        "2. If a topic keyword (like observability, evaluation, or Ollama) is not yet detailed, "
        "call `read_document` on the matching file.\n"
        "3. Report ONLY concrete facts explicitly stated in the tool outputs (use exact terms such as "
        "MemorySaver, HITL, interrupt_before, deterministic checks, LLM-as-a-Judge, num_ctx, "
        "nomic-embed-text). Do NOT invent claims not present in the source files.\n"
        "4. In your final response, output 6 to 10 concise bullet-point research notes with exact "
        "inline source filenames in brackets, e.g. [02_agent_architectures.md]."
    )
    human_prompt = f"Research topic: {topic}\nFocused search query: {query}"
    if critique and prior_notes:
        human_prompt += (
            f"\n\nCritic requested more research:\n{critique}\n"
            f"Existing notes summary:\n{prior_notes[:800]}"
        )

    convo: List[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]
    tool_logs: List[str] = []
    sources_found: set[str] = set(state.get("sources_used", []))
    final_text = ""

    # Bounded ReAct tool-calling loop inside the Researcher node
    for _ in range(4):
        response = llm_researcher.invoke(convo)
        convo.append(response)

        if not getattr(response, "tool_calls", None):
            final_text = _strip_thinking(str(response.content))
            break

        for call in response.tool_calls:
            tool_name = call["name"]
            tool_args = call.get("args", {})
            tool_fn = TOOL_MAP.get(tool_name)
            if tool_fn is None:
                result_str = f"Error: unknown tool '{tool_name}'."
            else:
                result_str = str(tool_fn.invoke(tool_args))

            tool_logs.append(f"  - tool `{tool_name}({tool_args})` -> {len(result_str)} chars")
            sources_found.update(_extract_sources_from_text(result_str, valid_sources))
            convo.append(ToolMessage(content=result_str, tool_call_id=call["id"]))

    # Safety net: if the model skipped calling tools or returned empty notes, run retrieval directly
    if not tool_logs or not final_text:
        method, chunks = search_kb_chunks(query, top_k=4)
        fallback_blocks = []
        for fname, score, chunk in chunks:
            sources_found.add(fname)
            fallback_blocks.append(f"### Source: [{fname}] (score={score:.3f})\n{chunk}")
        tool_logs.append(f"  - fallback retrieval ({method}) -> {len(chunks)} chunks")
        context = "\n\n".join(fallback_blocks)
        synthesis_prompt = [
            SystemMessage(
                content=(
                    "Summarize the key facts relevant to the topic as concise bullet points. "
                    "Cite exact filenames in brackets like [02_agent_architectures.md]."
                )
            ),
            HumanMessage(content=f"Topic: {topic}\n\nRetrieved Evidence:\n{context}"),
        ]
        synth_resp = _make_llm(temperature=0.0).invoke(synthesis_prompt)
        final_text = _strip_thinking(str(synth_resp.content))

    sources_sorted = sorted(sources_found | set(_extract_sources_from_text(final_text, valid_sources)))
    log_summary = (
        f"Researcher pass #{research_count} completed.\n"
        f"Tool calls:\n" + "\n".join(tool_logs) + "\n"
        f"Sources collected: {sources_sorted}\n\n"
        f"{final_text}"
    )

    return {
        "messages": [AIMessage(content=log_summary, name="Researcher")],
        "research_notes": final_text,
        "sources_used": sources_sorted,
        "research_count": research_count,
    }


def writer_node(state: ResearchSwarmState) -> Dict[str, Any]:
    """Writer specialist: drafts or revises a structured, cited technical brief."""
    topic = state["topic"]
    notes = state.get("research_notes", "")
    sources = state.get("sources_used", [])
    prior_draft = state.get("draft", "")
    critique = state.get("critique", "")
    revision_count = state.get("revision_count", 0) + 1

    system_prompt = (
        "You are a technical Writer specialist.\n"
        "Write a clear, accurate, well-structured technical brief using ONLY the provided research notes.\n"
        "Strict formatting requirements:\n"
        "- Length: 220 to 420 words.\n"
        "- Structure: Use markdown headings (at least 3 sections, e.g. `# Title`, `## Core Concepts`, "
        "`## Architecture & Operations`, `## Key Takeaways`).\n"
        "- Citations: Cite at least 2 source filenames inline in square brackets exactly as provided "
        "(for example: `[02_agent_architectures.md]`).\n"
        "- Do NOT invent facts or citations that are not in the research notes.\n"
        "- Output ONLY the markdown brief."
    )

    if prior_draft and critique:
        human_prompt = (
            f"Topic: {topic}\n"
            f"Allowed sources: {sources}\n\n"
            f"Research Notes:\n{notes}\n\n"
            f"Previous Draft:\n{prior_draft}\n\n"
            f"Critic Feedback to Address:\n{critique}\n\n"
            "Revise the brief so it resolves every point in the Critic feedback."
        )
    else:
        human_prompt = (
            f"Topic: {topic}\n"
            f"Allowed sources: {sources}\n\n"
            f"Research Notes:\n{notes}\n\n"
            "Write the initial technical brief now."
        )

    response = llm_writer.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ])
    draft = _strip_thinking(str(response.content))

    preview = draft[:300] + ("..." if len(draft) > 300 else "")
    msg = AIMessage(
        content=f"Writer produced Draft v{revision_count} ({len(draft.split())} words).\n\nPreview:\n{preview}",
        name="Writer",
    )
    return {
        "messages": [msg],
        "draft": draft,
        "revision_count": revision_count,
    }


def critic_node(state: ResearchSwarmState) -> Dict[str, Any]:
    """Critic specialist: combines deterministic checks with LLM-as-a-Judge review."""
    topic = state["topic"]
    notes = state.get("research_notes", "")
    draft = state.get("draft", "")
    valid_sources = get_available_filenames()
    revision_count = state.get("revision_count", 0)

    # 1. Deterministic audit checks
    metrics = audit_draft_metrics(draft, valid_sources)

    # 2. LLM rubric evaluation
    system_prompt = (
        "You are a strict technical Critic and QA Editor.\n"
        "Evaluate the draft against the user's topic and the research notes.\n"
        "Respond with ONLY a single valid JSON object matching this schema:\n"
        "{\n"
        '  "status": "approved" | "needs_revision" | "needs_research",\n'
        '  "scores": {\n'
        '    "accuracy": 1-5,\n'
        '    "completeness": 1-5,\n'
        '    "clarity": 1-5,\n'
        '    "citations": 1-5\n'
        "  },\n"
        '  "feedback": "Specific, actionable improvements (or brief praise if approved)."\n'
        "}\n"
        "Choose 'needs_research' only if the research notes themselves lack critical facts. "
        "Choose 'needs_revision' if any deterministic issue exists, facts drift from the notes, "
        "or structure/clarity can be improved. Choose 'approved' only when all scores are >= 4 "
        "and there are zero deterministic issues."
    )
    human_prompt = (
        f"Topic: {topic}\n\n"
        f"Deterministic Audit:\n"
        f"- Word count: {metrics['word_count']}\n"
        f"- Heading count: {metrics['heading_count']}\n"
        f"- Valid cited sources: {metrics['cited_sources']}\n"
        f"- Issues found: {metrics['issues']}\n\n"
        f"Research Notes:\n{notes}\n\n"
        f"Draft (v{revision_count}):\n{draft}"
    )

    response = llm_critic.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ])
    parsed = _parse_critic_json(str(response.content))

    status = str(parsed.get("status", "needs_revision")).lower().strip()
    if status not in {"approved", "needs_revision", "needs_research"}:
        status = "needs_revision"

    scores = parsed.get("scores", {})
    if not isinstance(scores, dict):
        scores = {}

    feedback = str(parsed.get("feedback", "")).strip()

    # Enforce deterministic gate: cannot approve if objective checks fail
    if not metrics["passed"]:
        status = "needs_revision"
        det_notes = "Deterministic check failures:\n- " + "\n- ".join(metrics["issues"])
        feedback = f"{det_notes}\n\nEditor notes: {feedback}" if feedback else det_notes

    # Enforce rubric threshold: require all numeric scores >= 4 for approval
    if status == "approved" and scores:
        low_scores = {k: v for k, v in scores.items() if isinstance(v, (int, float)) and v < 4}
        if low_scores:
            status = "needs_revision"
            feedback = f"Scores below threshold ({low_scores}). {feedback}".strip()

    review_msg = (
        f"Critic Verdict on Draft v{revision_count}: {status.upper()}\n"
        f"Metrics: words={metrics['word_count']}, headings={metrics['heading_count']}, "
        f"sources={metrics['cited_sources']}\n"
        f"Scores: {scores}\n"
        f"Feedback: {feedback}"
    )

    return {
        "messages": [AIMessage(content=review_msg, name="Critic")],
        "review_status": status,
        "critique": feedback,
        "critique_scores": scores,
    }
