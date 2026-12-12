"""The Temporal layer. Only the model is scripted; tools run in real MCP server processes.

Tests marked `temporal_server` run the workflow on a real dev server, which the SDK downloads on
first use. They are left out by default: uv run pytest -m temporal_server
"""

import asyncio
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta

import pytest
from helpers import ScriptedModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_to_dict

pytest.importorskip("temporalio")

from temporalio import workflow
from temporalio.client import WorkflowFailureError, WorkflowUpdateFailedError
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.testing import ActivityEnvironment, WorkflowEnvironment
from test_api import DONE, cancel_script, pending_orders, read_order

from support_agent.domains import Domain
from support_agent.graph.approval import ApprovalDecision
from support_agent.mcp_server.client import connect_tools
from support_agent.temporal.activities import AgentActivities
from support_agent.temporal.models import (
    TASK_QUEUE,
    ActInput,
    ConversationInput,
    Review,
    ThinkInput,
)
from support_agent.temporal.worker import WORKFLOW_RUNNER, make_worker
from support_agent.temporal.workflow import ConversationWorkflow


@pytest.fixture
def scenario(make_settings):
    """Run `test(world)` with a Temporal server and real tools."""

    def run(test):
        async def main():
            async with (
                await WorkflowEnvironment.start_local(
                    data_converter=pydantic_data_converter
                ) as env,
                AsyncExitStack() as stack,
            ):
                tools = await connect_tools(stack, [Domain.RETAIL], make_settings())
                await test(World(env.client, tools, make_settings()))

        asyncio.run(main())

    return run


@pytest.fixture
def steps(make_settings):
    """Run `test(think, act, model)` with the activities alone, so without a Temporal server."""

    def run(script, test):
        async def main():
            async with AsyncExitStack() as stack:
                tools = await connect_tools(stack, [Domain.RETAIL], make_settings())
                model = ScriptedModel(script=script, seen=[])
                activities = AgentActivities(tools, lambda _: model, make_settings())
                env = ActivityEnvironment()

                async def think(messages, decision=None):
                    data = ThinkInput(domain=Domain.RETAIL, messages=messages, decision=decision)
                    # Through JSON and back, as Temporal would send it.
                    data = ThinkInput.model_validate_json(data.model_dump_json())
                    return await env.run(activities.think, data)

                async def act(call):
                    return await env.run(activities.act, ActInput(domain=Domain.RETAIL, call=call))

                await test(think, act, model)

        asyncio.run(main())

    return run


async def until_review(think, act):
    """Carry out the steps the workflow would, up to the first review request."""
    result = await think(messages_to_dict([HumanMessage("Cancel my order")]))
    while result.call:
        result = await think([*result.messages, await act(result.call)])
    return result


def test_workflow_loads_in_the_temporal_sandbox():
    """What a worker does first when it starts."""
    definition = workflow._Definition.must_from_class(ConversationWorkflow)

    async def prepare():  # a worker does this inside its event loop
        WORKFLOW_RUNNER.prepare_workflow(definition)

    asyncio.run(prepare())
    assert set(definition.updates) == {"say", "review"}


def test_steps_stop_for_review_then_apply_the_decision(steps):
    async def test(think, act, model):
        waiting = await until_review(think, act)
        assert waiting.request.tool == "cancel_pending_order"
        assert waiting.call is None
        calls_so_far = len(model.seen)
        approved = await think(waiting.messages, ApprovalDecision(decision="approve"))
        assert approved.call["name"] == "cancel_pending_order"
        assert len(model.seen) == calls_so_far  # approving must not ask the model to choose again
        result = await think([*approved.messages, await act(approved.call)])
        assert '"status": "cancelled"' in last_tool_result(model)
        assert (result.call, result.request) == (None, None)

    steps([*cancel_script(), DONE], test)


def test_steps_deny_and_bad_edit(steps):
    order, _ = pending_orders()[0]
    other = next(o for o, _ in pending_orders() if o.user_id != order.user_id)

    async def test(think, act, model):
        waiting = await until_review(think, act)
        edit = {"order_id": other.order_id, "reason": "no longer needed"}
        refused = await think(waiting.messages, ApprovalDecision(decision="edit", arguments=edit))
        assert refused.request.id == waiting.request.id
        assert other.order_id in refused.request.error
        assert refused.call is None
        denied = await think(
            refused.messages, ApprovalDecision(decision="deny", reason="Fraud check")
        )
        assert (denied.call, denied.request) == (None, None)
        assert "Fraud check" in last_tool_result(model)

    steps([*cancel_script(), DONE], test)


class World:
    def __init__(self, client, tools, settings):
        self.client, self.tools, self.settings = client, tools, settings

    @asynccontextmanager
    async def worker(self, script):
        model = ScriptedModel(script=script, seen=[])
        activities = AgentActivities(self.tools, lambda _: model, self.settings)
        async with make_worker(self.client, activities):
            yield model

    async def start(self, **options):
        return await self.client.start_workflow(
            ConversationWorkflow.run,
            ConversationInput(domain=Domain.RETAIL, **options),
            id=str(uuid.uuid4()),
            task_queue=TASK_QUEUE,
        )


async def say(handle, text="Cancel my order"):
    return await handle.execute_update(ConversationWorkflow.say, text)


async def review(handle, view, decision="approve", **fields):
    answer = Review(
        request_id=view.request.id,
        decision=ApprovalDecision(decision=decision, reviewer="sam", **fields),
    )
    return await handle.execute_update(ConversationWorkflow.review, answer)


def last_tool_result(model):
    return next(m.text for m in reversed(model.seen[-1]) if isinstance(m, ToolMessage))


@pytest.mark.temporal_server
def test_approve(scenario):
    async def test(world):
        async with world.worker([*cancel_script(), read_order(), DONE]) as model:
            handle = await world.start()
            view = await say(handle)
            assert (view.status, view.request.tool) == ("pending_approval", "cancel_pending_order")
            view = await review(handle, view)
            assert (view.status, view.reply) == ("replied", DONE.text)
            assert '"status": "cancelled"' in last_tool_result(model)
            assert [a["reviewer"] for a in view.approvals] == ["sam"]

    scenario(test)


@pytest.mark.temporal_server
def test_deny_and_bad_edit(scenario):
    other = next(o for o, _ in pending_orders() if o.user_id != pending_orders()[0][0].user_id)

    async def test(world):
        async with world.worker([*cancel_script(), read_order(), DONE]) as model:
            handle = await world.start()
            view = await say(handle)
            edit = {"order_id": other.order_id, "reason": "no longer needed"}
            with pytest.raises(WorkflowUpdateFailedError) as refused:
                await review(handle, view, "edit", arguments=edit)
            assert other.order_id in str(refused.value.cause)
            assert (await handle.query(ConversationWorkflow.view)).status == "pending_approval"
            await review(handle, view, "deny", reason="Fraud check")
            assert '"status": "pending"' in last_tool_result(model)

    scenario(test)


@pytest.mark.temporal_server
def test_pending_review_survives_a_worker_crash(scenario):
    async def test(world):
        async with world.worker(cancel_script()):
            handle = await world.start()
            view = await say(handle)
        async with world.worker([read_order(), DONE]) as model:
            assert (await review(handle, view)).reply == DONE.text
            assert '"status": "cancelled"' in last_tool_result(model)

    scenario(test)


@pytest.mark.temporal_server
def test_unreviewed_action_is_denied_after_the_timeout(scenario):
    async def test(world):
        async with world.worker([*cancel_script(), read_order(), DONE]) as model:
            handle = await world.start(review_timeout=timedelta(seconds=1))
            view = await say(handle)
            for _ in range(100):
                if (await handle.query(ConversationWorkflow.view)).status == "replied":
                    break
                await asyncio.sleep(0.1)
            final = await handle.query(ConversationWorkflow.view)
            assert final.approvals[0]["reviewer"] == "timeout"
            assert '"status": "pending"' in last_tool_result(model)
            with pytest.raises(WorkflowUpdateFailedError):  # too late to approve
                await review(handle, view)

    scenario(test)


@pytest.mark.temporal_server
def test_customer_must_wait_and_stale_reviews_are_refused(scenario):
    async def test(world):
        async with world.worker([*cancel_script(), DONE]):
            handle = await world.start()
            view = await say(handle)
            with pytest.raises(WorkflowUpdateFailedError):
                await say(handle, "hello?")
            stale = view.model_copy(
                update={"request": view.request.model_copy(update={"id": "other"})}
            )
            with pytest.raises(WorkflowUpdateFailedError):
                await review(handle, stale)
            assert (await review(handle, view)).status == "replied"

    scenario(test)


@pytest.mark.temporal_server
def test_failed_write_is_never_retried_but_a_read_is(scenario):
    attempts = {"cancel_pending_order": 0, "get_order_details": 0}

    async def test(world):
        for tool in world.tools[Domain.RETAIL]:
            if tool.name in attempts:
                run = tool.coroutine

                async def flaky(*args, _run=run, _name=tool.name, **kwargs):
                    attempts[_name] += 1
                    if _name == "cancel_pending_order" or attempts[_name] == 1:
                        raise ConnectionError("tool server went away")
                    return await _run(*args, **kwargs)

                tool.coroutine = flaky
        async with world.worker([*cancel_script(), DONE]) as model:
            handle = await world.start()
            await review(handle, await say(handle))
            assert attempts == {"cancel_pending_order": 1, "get_order_details": 2}
            assert "not known whether it took effect" in last_tool_result(model)

    scenario(test)


@pytest.mark.temporal_server
def test_idle_conversation_ends(scenario):
    async def test(world):
        async with world.worker([AIMessage("Hi")]):
            handle = await world.start(idle_timeout=timedelta(seconds=2))
            assert (await say(handle, "hi")).reply == "Hi"
            try:
                assert (await handle.result()).reply == "Hi"
            except WorkflowFailureError as error:
                raise AssertionError(error.cause) from error

    scenario(test)
