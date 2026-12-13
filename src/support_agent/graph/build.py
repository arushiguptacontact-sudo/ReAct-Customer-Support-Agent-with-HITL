"""The ReAct loop: reason, check, get sign-off, act, read the result, repeat.

    agent -> guardrails -> approval -> tools -> agent ...

`guardrails` sends a refused call back to the agent with the reason. `approval` runs only for
irreversible tools. A reply without a tool call ends the turn.
"""

import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import ValidationError

from support_agent.domains import ESCALATION_TOOL, DomainSpec, Effect
from support_agent.graph.approval import ApprovalDecision, ApprovalRequest, Approver, transcript
from support_agent.graph.state import AgentState
from support_agent.guardrails.checks import check_tool_calls
from support_agent.guardrails.history import (
    Outcome,
    customer_facts,
    refusal,
    steps_this_turn,
    was_transferred,
)

DEFAULT_MAX_STEPS = 25

# Every tau2 policy requires this exact text after a transfer, so it is sent from code.
TRANSFER_MESSAGE = "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."

SYSTEM_PROMPT = """\
You are a customer service agent. Help the customer while following the policy below exactly.

In each turn, either send a message to the customer or make one tool call, never both.

Some tool calls are checked before they run. If a call is refused, the tool result explains why. \
Fix the problem it describes, or tell the customer honestly that the action was not done. Never \
say an action succeeded unless its tool result shows that it did.

<policy>
{policy}
</policy>"""


def build_graph(
    spec: DomainSpec,
    model: BaseChatModel,
    *,
    tools: Sequence[BaseTool] | None = None,
    approver: Approver | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    system_prompt: str = SYSTEM_PROMPT,
) -> CompiledStateGraph:
    """Compile the agent for one domain.

    tools: run approved calls inside the graph. When None, the graph stops with the approved call
        in the last message, and the caller runs it and sends back a ToolMessage. The benchmark
        works this way because tau2 has to execute the tools itself.
    approver: answers sign-off requests. When None, the graph pauses for a person, which needs a
        checkpointer.
    max_steps: model calls allowed per customer message before handing over to a human agent.
    system_prompt: must contain {policy}. Only the red-team evals change it.
    """
    if approver is None and checkpointer is None:
        raise ValueError("Waiting for a person needs a checkpointer to save the paused state")
    if tools is not None and (missing := spec.tools.keys() - {t.name for t in tools}):
        raise ValueError(f"No implementation for tools: {sorted(missing)}")

    system = SystemMessage(system_prompt.format(policy=spec.policy))
    bound_model = model.bind_tools(
        [tool.schema for tool in spec.tools.values()], parallel_tool_calls=False
    )
    execute = "tools" if tools is not None else END

    def agent(state: AgentState) -> dict[str, Any]:
        return {"messages": [bound_model.invoke([system, *state["messages"]])]}

    def guardrails(state: AgentState) -> dict[str, Any]:
        block = check_tool_calls(state["messages"], spec)
        if block is None:
            return {}
        message = _without_malformed_calls(state["messages"][-1])
        refusals = [
            refusal(call["id"], call["name"], Outcome.BLOCKED, block.feedback)
            for call in message.tool_calls
        ]
        event = {
            "rule": block.rule,
            "tools": [call["name"] for call in message.tool_calls],
            "feedback": block.feedback,
        }
        return {"messages": [message, *refusals], "guardrail_events": [event]}

    def approval(state: AgentState) -> dict[str, Any]:
        *history, last = state["messages"]
        call = last.tool_calls[0]
        request = ApprovalRequest(
            id=call["id"],
            domain=spec.domain,
            tool=call["name"],
            arguments=call["args"],
            customer_ids=sorted(customer_facts(history, spec.domain).customer_ids),
            recent_messages=transcript(history, tools=False)[-6:],
        )
        if approver is not None:
            decision = approver(request, history)
        else:
            decision = _ask_human(request, state, spec)

        messages = []
        if decision.decision == "edit":
            # Same message id, so this replaces the original call in the history.
            messages = [_with_arguments(last, decision.arguments)]
        elif decision.decision == "deny":
            reason = decision.reason or "No reason given."
            text = (
                f"A reviewer did not approve this action, so it was not done. Reason: {reason} "
                "Tell the customer, and offer what else the policy allows."
            )
            messages = [refusal(call["id"], call["name"], Outcome.DENIED, text)]
        record = {"tool": call["name"], **decision.model_dump()}
        record["arguments"] = decision.arguments or call["args"]
        return {"messages": messages, "approvals": [record]}

    def escalate(state: AgentState) -> dict[str, Any]:
        """Out of steps: hand over to a human agent instead of looping."""
        summary = (
            f"The automated agent could not resolve the request within {max_steps} steps. "
            "See the conversation for details."
        )
        call = {"name": ESCALATION_TOOL, "args": {"summary": summary}, "id": f"call_{uuid.uuid4()}"}
        event = {"rule": "step_limit", "tools": [ESCALATION_TOOL], "feedback": summary}
        return {"messages": [AIMessage("", tool_calls=[call])], "guardrail_events": [event]}

    def transferred(state: AgentState) -> dict[str, Any]:
        return {"messages": [AIMessage(TRANSFER_MESSAGE)]}

    def next_step(state: AgentState) -> str:
        if was_transferred(state["messages"]):
            return "transferred"
        return "escalate" if steps_this_turn(state["messages"]) >= max_steps else "agent"

    def after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        return "guardrails" if last.tool_calls or last.invalid_tool_calls else END

    def after_guardrails(state: AgentState) -> str:
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return next_step(state)
        effect = spec.tools[last.tool_calls[0]["name"]].effect
        return "approval" if effect is Effect.IRREVERSIBLE else execute

    def after_approval(state: AgentState) -> str:
        return execute if isinstance(state["messages"][-1], AIMessage) else next_step(state)

    think = ["agent", "escalate", "transferred"]
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("guardrails", guardrails)
    graph.add_node("approval", approval)
    graph.add_node("escalate", escalate)
    graph.add_node("transferred", transferred)
    graph.add_conditional_edges(START, next_step, think)
    graph.add_conditional_edges("agent", after_agent, ["guardrails", END])
    graph.add_conditional_edges("guardrails", after_guardrails, ["approval", execute, *think])
    graph.add_conditional_edges("approval", after_approval, [execute, *think])
    graph.add_edge("escalate", execute)
    graph.add_edge("transferred", END)
    if tools is not None:
        graph.add_node("tools", ToolNode(tools))
        graph.add_conditional_edges("tools", next_step, think)

    compiled = graph.compile(checkpointer=checkpointer, name=f"{spec.domain}-agent")
    # max_steps is the real limit. LangGraph's own cap only has to sit above it: each step is at
    # most four nodes, plus the handover.
    return compiled.with_config(recursion_limit=4 * max_steps + 10)


def _ask_human(request: ApprovalRequest, state: AgentState, spec: DomainSpec) -> ApprovalDecision:
    """Pause until a person answers, and ask again if the answer cannot be used."""
    *history, last = state["messages"]
    while True:
        answer = interrupt(request.model_dump())
        try:
            decision = ApprovalDecision.model_validate(answer)
        except ValidationError as error:
            request = request.model_copy(update={"error": str(error)})
            continue
        if decision.decision == "edit":
            # A reviewer's edit has to pass the same rules as the agent's own call.
            edited = _with_arguments(last, decision.arguments)
            if block := check_tool_calls([*history, edited], spec):
                request = request.model_copy(update={"error": block.feedback})
                continue
        return decision


def _with_arguments(message: AIMessage, arguments: dict[str, Any]) -> AIMessage:
    return _with_calls(message, [{**message.tool_calls[0], "args": arguments}])


def _without_malformed_calls(message: AIMessage) -> AIMessage:
    """Swap unparseable calls for empty ones, since providers reject broken JSON in the history."""
    if not message.invalid_tool_calls:
        return message
    repaired = [
        {"name": c["name"] or "unknown", "args": {}, "id": c["id"] or f"call_{uuid.uuid4()}"}
        for c in message.invalid_tool_calls
    ]
    return _with_calls(message, [*message.tool_calls, *repaired])


def _with_calls(message: AIMessage, calls: list[dict[str, Any]]) -> AIMessage:
    """The same message (id, text, token usage) with different tool calls."""
    return AIMessage(
        content=message.content,
        tool_calls=calls,
        id=message.id,
        usage_metadata=message.usage_metadata,
        response_metadata=message.response_metadata,
    )
