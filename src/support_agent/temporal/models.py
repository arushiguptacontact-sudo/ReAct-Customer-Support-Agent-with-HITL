"""What crosses the boundary between client, workflow and activities."""

from datetime import timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from support_agent.domains import Domain
from support_agent.graph.approval import ApprovalDecision, ApprovalRequest

TASK_QUEUE = "support-agent"

Messages = list[dict[str, Any]]  # from langchain_core.messages.messages_to_dict


class ConversationInput(BaseModel):
    domain: Domain
    review_timeout: timedelta = timedelta(hours=24)  # then the action is denied
    idle_timeout: timedelta = timedelta(hours=24)  # then the conversation ends
    # Carried over when a long conversation continues as a new run.
    messages: Messages = Field(default_factory=list)
    approvals: list[dict[str, Any]] = Field(default_factory=list)


class ThinkInput(BaseModel):
    domain: Domain
    messages: Messages
    decision: ApprovalDecision | None = None  # answers the review the last message is waiting for


class ThinkOutput(BaseModel):
    messages: Messages
    approvals: list[dict[str, Any]]
    request: ApprovalRequest | None  # set when a person has to decide
    call: dict[str, Any] | None  # set when an approved or harmless tool call is ready to run


class ActInput(BaseModel):
    domain: Domain
    call: dict[str, Any]


class Review(BaseModel):
    request_id: str
    decision: ApprovalDecision


class View(BaseModel):
    status: Literal["working", "replied", "pending_approval"]
    reply: str | None  # the agent's latest message
    request: ApprovalRequest | None
    approvals: list[dict[str, Any]]
