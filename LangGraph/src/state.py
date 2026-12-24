from typing import Annotated, List, TypedDict
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[List, add_messages] # the add_messages reducer merges the new messages with existing ones, normally appending new messages or replacing messages with matching IDs.
    current_code: str
    review_status: str # "approved" or "rejected"
    feedback: str
    next_step: str