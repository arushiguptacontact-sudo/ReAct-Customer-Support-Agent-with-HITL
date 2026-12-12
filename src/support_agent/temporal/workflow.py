"""A conversation as a durable workflow.

Temporal records every step, so the conversation continues from where it was after a crash, a
deploy or a long wait for a reviewer. Compared with the SQLite API, it also:

- denies an action that nobody reviews in time
- retries model calls until they work
- never retries a call that changes data; the agent is told to check whether it took effect
"""

import asyncio
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError

with workflow.unsafe.imports_passed_through():
    from langchain_core.messages import HumanMessage, messages_to_dict

    from support_agent.domains import WRITE_EFFECTS
    from support_agent.graph.approval import ApprovalDecision, ApprovalRequest
    from support_agent.guardrails.history import interrupted
    from support_agent.temporal.activities import AgentActivities
    from support_agent.temporal.models import (
        ActInput,
        ConversationInput,
        Review,
        ThinkInput,
        ThinkOutput,
        View,
    )


@workflow.defn
class ConversationWorkflow:
    @workflow.init
    def __init__(self, data: ConversationInput) -> None:
        self._data = data
        self._messages = data.messages
        self._approvals = data.approvals
        self._working = False
        self._request: ApprovalRequest | None = None
        self._decision: ApprovalDecision | None = None

    @workflow.run
    async def run(self, data: ConversationInput) -> View:
        while True:
            try:
                await workflow.wait_condition(lambda: self._working, timeout=data.idle_timeout)
            except TimeoutError:
                return self.view()
            await self._take_turn()
            self._working = False
            await workflow.wait_condition(workflow.all_handlers_finished)
            if workflow.info().is_continue_as_new_suggested() and not self._working:
                carried = {"messages": self._messages, "approvals": self._approvals}
                workflow.continue_as_new(data.model_copy(update=carried))

    async def _take_turn(self) -> None:
        result = await self._think()
        while True:
            if result.request:
                result = await self._think(await self._review(result.request))
            elif result.call:
                self._messages.append(await self._act(result.call))
                result = await self._think()
            else:
                return

    async def _review(self, request: ApprovalRequest) -> ApprovalDecision:
        self._request = request
        try:
            await workflow.wait_condition(
                lambda: self._decision is not None, timeout=self._data.review_timeout
            )
        except TimeoutError:
            self._decision = ApprovalDecision(
                decision="deny", reason="Nobody reviewed it in time.", reviewer="timeout"
            )
        decision, self._decision, self._request = self._decision, None, None
        return decision

    async def _think(self, decision: ApprovalDecision | None = None) -> ThinkOutput:
        result = await workflow.execute_activity_method(
            AgentActivities.think,
            ThinkInput(domain=self._data.domain, messages=self._messages, decision=decision),
            start_to_close_timeout=timedelta(minutes=10),
            retry_policy=RetryPolicy(maximum_interval=timedelta(minutes=1)),
        )
        self._messages = result.messages
        self._approvals += result.approvals
        return result

    async def _act(self, call: dict) -> dict:
        changes_data = call["name"] in WRITE_EFFECTS[self._data.domain]
        try:
            return await workflow.execute_activity_method(
                AgentActivities.act,
                ActInput(domain=self._data.domain, call=call),
                start_to_close_timeout=timedelta(minutes=1),
                retry_policy=RetryPolicy(maximum_attempts=1 if changes_data else 3),
            )
        except ActivityError as error:
            if isinstance(error.cause, asyncio.CancelledError):
                raise
            return messages_to_dict([interrupted(call["id"], call["name"])])[0]

    @workflow.update
    async def say(self, text: str) -> View:
        """The customer sends a message. Returns the reply, or that a review is needed."""
        self._messages.append(messages_to_dict([HumanMessage(text)])[0])
        self._working = True
        return await self._settled()

    @say.validator
    def _check_say(self, text: str) -> None:
        if not text.strip():
            raise ApplicationError("The message is empty")
        if self._working:
            raise ApplicationError("The last message is still being handled or reviewed")

    @workflow.update
    async def review(self, review: Review) -> View:
        """A reviewer answers the waiting request."""
        self._decision = review.decision
        view = await self._settled()
        if view.request and view.request.id == review.request_id and view.request.error:
            raise ApplicationError(f"Still waiting: {view.request.error}")
        return view

    @review.validator
    def _check_review(self, review: Review) -> None:
        if self._decision or not self._request or self._request.id != review.request_id:
            raise ApplicationError("That action is no longer waiting for review")

    async def _settled(self) -> View:
        await workflow.wait_condition(
            lambda: not self._working or (self._request is not None and self._decision is None)
        )
        return self.view()

    @workflow.query
    def view(self) -> View:
        status = "replied"
        if self._working:
            status = "pending_approval" if self._request else "working"
        reply = next(
            (
                m["data"]["content"]
                for m in reversed(self._messages)
                if m["type"] == "ai" and m["data"]["content"]
            ),
            None,
        )
        return View(status=status, reply=reply, request=self._request, approvals=self._approvals)
