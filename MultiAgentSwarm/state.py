from typing import Annotated, Dict, List, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ResearchSwarmState(TypedDict):
    """Shared state passed across all nodes in the Researcher-Writer-Critic swarm."""

    # Message history merged across steps via LangGraph's add_messages reducer
    messages: Annotated[List[BaseMessage], add_messages]

    # User request and active research query
    topic: str
    research_query: str

    # Artifacts produced by specialist agents
    research_notes: str
    sources_used: List[str]
    draft: str

    # Critic review state and loop controls
    revision_count: int
    max_revisions: int
    research_count: int
    review_status: str  # "pending" | "approved" | "needs_revision" | "needs_research"
    critique: str
    critique_scores: Dict[str, int]

    # Supervisor routing decision
    next_step: str  # "Researcher" | "Writer" | "Critic" | "FINISH"
