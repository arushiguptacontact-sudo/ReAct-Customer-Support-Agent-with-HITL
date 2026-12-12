"""The work Temporal runs and records: model calls in `think`, tool calls in `act`."""

import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, messages_from_dict, messages_to_dict
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from openinference.instrumentation import using_attributes
from temporalio import activity

from support_agent.config import ApprovalMode, Settings
from support_agent.domains import Domain, load_spec
from support_agent.graph.approval import ApprovalRequest, make_approver
from support_agent.graph.build import build_graph
from support_agent.temporal.models import ActInput, ThinkInput, ThinkOutput


class AgentActivities:
    def __init__(
        self,
        tools: Mapping[Domain, Sequence[BaseTool]],
        make_model: Callable[[str], BaseChatModel],
        settings: Settings,
    ) -> None:
        self._tools = {domain: {t.name: t for t in group} for domain, group in tools.items()}
        # Scratch space for one activity at a time. Temporal holds the conversation.
        self._saver = InMemorySaver()
        self._graphs = {}
        for domain in tools:
            spec = load_spec(domain)
            judge = None
            if settings.approval_mode is ApprovalMode.POLICY_JUDGE:
                judge = make_model(settings.judge_model)
            # No `tools`, so the graph stops at each call that is ready to run and the workflow
            # runs it as a separate activity with its own retry rules.
            self._graphs[domain] = build_graph(
                spec,
                make_model(settings.agent_model),
                approver=make_approver(settings.approval_mode, spec, judge),
                checkpointer=self._saver,
            )

    @activity.defn
    async def think(self, data: ThinkInput) -> ThinkOutput:
        """Run the agent until it replies, has a call ready to run, or needs a person.

        Safe to retry: it changes nothing outside the workflow.
        """
        graph = self._graphs[data.domain]
        thread = str(uuid.uuid4())
        config: dict[str, Any] = {"configurable": {"thread_id": thread}}
        messages = {"messages": messages_from_dict(data.messages)}
        session = activity.info().workflow_id
        try:
            with using_attributes(session_id=session, metadata={"domain": data.domain.value}):
                if data.decision is None:
                    await graph.ainvoke(messages, config)
                else:
                    # Put the graph back to just after the agent chose the action, let it ask for
                    # the review again, then give it the answer. No model runs until then.
                    await graph.aupdate_state(config, messages, as_node="agent")
                    await graph.ainvoke(None, config)
                    await graph.ainvoke(Command(resume=data.decision.model_dump()), config)
            state = await graph.aget_state(config)
        finally:
            await self._saver.adelete_thread(thread)

        last = state.values["messages"][-1]
        request = None
        if state.interrupts:
            request = ApprovalRequest.model_validate(state.interrupts[0].value)
        ready = request is None and isinstance(last, AIMessage) and bool(last.tool_calls)
        return ThinkOutput(
            messages=messages_to_dict(state.values["messages"]),
            approvals=state.values.get("approvals", []),
            request=request,
            call=dict(last.tool_calls[0]) if ready else None,
        )

    @activity.defn
    async def act(self, data: ActInput) -> dict[str, Any]:
        """Run one tool call. The workflow never retries this for a call that changes data."""
        tool = self._tools[data.domain][data.call["name"]]
        message = await tool.ainvoke({**data.call, "type": "tool_call"})
        return messages_to_dict([message])[0]
