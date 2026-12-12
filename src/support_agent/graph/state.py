"""Graph state. Plain dicts and messages only, so any checkpointer can store it."""

import operator
from typing import Annotated, Any

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    # One entry per guardrail block: {"rule", "tools", "feedback"}
    guardrail_events: Annotated[list[dict[str, Any]], operator.add]
    # One entry per sign-off: {"tool", "arguments", "decision", "reason", "reviewer"}
    approvals: Annotated[list[dict[str, Any]], operator.add]
