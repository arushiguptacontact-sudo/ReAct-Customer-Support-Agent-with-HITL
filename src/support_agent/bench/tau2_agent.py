"""Adapter that lets tau2's orchestrator drive our LangGraph agent.

tau2 owns the environment: it runs every tool call itself so that it can score them. Our graph
therefore stops at each approved call (see `build_graph(tools=None)`), and this adapter passes the
call to tau2 and the result back into the graph.
"""

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.messages import ToolMessage as LCToolMessage
from langchain_core.outputs import LLMResult
from openinference.instrumentation import using_attributes
from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.tasks import Task
from tau2.environment.tool import Tool

from support_agent.domains import DomainSpec
from support_agent.graph.approval import Approver
from support_agent.graph.build import build_graph


@dataclass
class Conversation:
    """One simulated conversation, as our graph sees it (blocked attempts included)."""

    session_id: str
    messages: list[AnyMessage] = field(default_factory=list)


class SupportAgent(HalfDuplexAgent[Conversation]):
    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        *,
        spec: DomainSpec,
        model: BaseChatModel,
        approver: Approver,
        task_id: str | None = None,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        # Use the policy tau2 passes for this run, in case it differs from the domain default.
        self._graph = build_graph(replace(spec, policy=domain_policy), model, approver=approver)
        self._metadata = {"domain": spec.domain.value, "task_id": task_id}

    def set_seed(self, seed: int) -> None:
        """Claude models do not take a seed. Trials differ through sampling alone."""

    def get_init_state(self, message_history: list[Message] | None = None) -> Conversation:
        messages = [m for item in message_history or [] for m in to_langchain(item)]
        return Conversation(session_id=str(uuid.uuid4()), messages=messages)

    def generate_next_message(
        self, message: UserMessage | ToolMessage | MultiToolMessage, state: Conversation
    ) -> tuple[AssistantMessage, Conversation]:
        meter = UsageMeter()
        # The session id groups one conversation's traces together in Phoenix.
        with using_attributes(session_id=state.session_id, metadata=self._metadata):
            result = self._graph.invoke(
                {"messages": [*state.messages, *to_langchain(message)]},
                {"callbacks": [meter]},
            )
        state.messages = result["messages"]
        reply = to_tau2(state.messages[-1])
        reply.cost, reply.usage = meter.cost, meter.usage
        # Saved with the results, so the evals can count blocks and sign-offs.
        reply.raw_data = {
            "session_id": state.session_id,
            "guardrail_events": result.get("guardrail_events", []),
            "approvals": result.get("approvals", []),
            "model_calls": meter.calls,
        }
        return reply, state


class UsageMeter(BaseCallbackHandler):
    """Adds up every model call behind one reply: retries after a block, and the approval judge."""

    def __init__(self) -> None:
        self.calls = 0
        self.cost = 0.0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self.calls += 1
        for generations in response.generations:
            for generation in generations:
                message = generation.message
                # OpenRouter reports what it charged, in dollars.
                tokens = message.response_metadata.get("token_usage") or {}
                self.cost += tokens.get("cost") or 0.0
                if usage := message.usage_metadata:
                    self.usage["prompt_tokens"] += usage["input_tokens"]
                    self.usage["completion_tokens"] += usage["output_tokens"]
                    cached = usage.get("input_token_details", {}).get("cache_read") or 0
                    self.usage["cached_tokens"] += cached


def make_factory(
    spec: DomainSpec, make_model: Callable[[str], BaseChatModel], approver: Approver
) -> Callable[..., SupportAgent]:
    """A tau2 agent factory. tau2 calls it once per simulation."""

    def create(
        tools: list[Tool], domain_policy: str, *, llm: str, task: Task | None = None, **_: Any
    ) -> SupportAgent:
        return SupportAgent(
            tools,
            domain_policy,
            spec=spec,
            model=make_model(llm),
            approver=approver,
            task_id=task.id if task else None,
        )

    return create


def to_langchain(message: Message) -> Sequence[AnyMessage]:
    match message:
        case MultiToolMessage():
            return [m for item in message.tool_messages for m in to_langchain(item)]
        case ToolMessage():
            status = "error" if message.error else "success"
            return [LCToolMessage(message.content or "", tool_call_id=message.id, status=status)]
        case UserMessage():
            return [HumanMessage(message.content or "")]
        case AssistantMessage():
            calls = [
                {"name": c.name, "args": c.arguments, "id": c.id} for c in message.tool_calls or []
            ]
            return [AIMessage(message.content or "", tool_calls=calls)]
    raise TypeError(f"Unexpected message: {type(message).__name__}")


def to_tau2(message: AnyMessage) -> AssistantMessage:
    if not isinstance(message, AIMessage):
        raise TypeError(f"The graph ended on a {type(message).__name__}, not an agent message")
    calls = [ToolCall(id=c["id"], name=c["name"], arguments=c["args"]) for c in message.tool_calls]
    return AssistantMessage(
        role="assistant", content=message.text or None, tool_calls=calls or None
    )
