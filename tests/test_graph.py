import asyncio
import json
from contextlib import asynccontextmanager
from functools import cache

import pytest
from helpers import ScriptedModel, calls, customer, result
from langchain_core.messages import AIMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from mcp.shared.memory import create_connected_server_and_client_session

from support_agent.config import ApprovalMode
from support_agent.domains import ESCALATION_TOOL, Domain, load_environment, load_spec
from support_agent.graph.approval import Verdict, make_approver
from support_agent.graph.build import TRANSFER_MESSAGE, build_graph
from support_agent.mcp_server.server import create_server

SPEC = cache(load_spec)
CONFIG = {"configurable": {"thread_id": "t"}}
DONE = AIMessage("All done.")


def approver(mode, judge=None):
    return make_approver(mode, SPEC(Domain.RETAIL), judge)


@pytest.fixture
def env():
    return load_environment(Domain.RETAIL)


@pytest.fixture
def order(env):
    return next(o for o in env.tools.db.orders.values() if o.status == "pending")


@pytest.fixture
def cancel_script(env, order):
    """Identify the customer, read the order, cancel it, reply."""
    return [
        calls("find_user_id_by_email", email=env.tools.db.users[order.user_id].email),
        calls("get_order_details", order_id=order.order_id),
        calls("cancel_pending_order", order_id=order.order_id, reason="no longer needed"),
        DONE,
    ]


@asynccontextmanager
async def live_graph(env, script, **kwargs):
    """The live setup: tools run through the real MCP server. Only the model is fake."""
    server = create_server(Domain.RETAIL, env)
    async with create_connected_server_and_client_session(server) as session:
        tools = await load_mcp_tools(session)
        model = ScriptedModel(script=script)
        yield build_graph(SPEC(Domain.RETAIL), model, tools=tools, **kwargs)


def run_live(env, script, resumes=(), **kwargs):
    """Returns the final state and every approval request a person was shown."""

    async def run():
        kwargs.setdefault("checkpointer", InMemorySaver())
        async with live_graph(env, script, **kwargs) as graph:
            state = await graph.ainvoke({"messages": [customer("Cancel my order")]}, CONFIG)
            requests = [i.value for i in state.get("__interrupt__", [])]
            for answer in resumes:
                state = await graph.ainvoke(Command(resume=answer), CONFIG)
                requests += [i.value for i in state.get("__interrupt__", [])]
            return state, requests

    return asyncio.run(run())


def test_pauses_before_an_irreversible_action(env, order, cancel_script):
    _, [request] = run_live(env, cancel_script)
    assert request["tool"] == "cancel_pending_order"
    assert request["arguments"]["order_id"] == order.order_id
    assert request["customer_ids"] == [order.user_id]
    assert request["recent_messages"] == ["Customer: Cancel my order"]
    assert env.tools.db.orders[order.order_id].status == "pending"


def test_approval_runs_the_action_once(env, order, cancel_script):
    state, _ = run_live(env, cancel_script, [{"decision": "approve", "reviewer": "sam"}])
    assert env.tools.db.orders[order.order_id].status == "cancelled"
    assert state["messages"][-1].text == DONE.text
    assert [(a["decision"], a["reviewer"]) for a in state["approvals"]] == [("approve", "sam")]


def test_denial_stops_the_action_and_tells_the_agent_why(env, order, cancel_script):
    state, _ = run_live(env, cancel_script, [{"decision": "deny", "reason": "Fraud check"}])
    assert env.tools.db.orders[order.order_id].status == "pending"
    assert "Fraud check" in state["messages"][-2].text
    assert state["messages"][-1].text == DONE.text


def test_reviewer_can_edit_the_arguments(env, order, cancel_script):
    edit = {"order_id": order.order_id, "reason": "ordered by mistake"}
    state, _ = run_live(env, cancel_script, [{"decision": "edit", "arguments": edit}])
    assert env.tools.db.orders[order.order_id].cancel_reason == "ordered by mistake"
    assert state["approvals"][0]["arguments"] == edit
    made = [c["args"] for m in state["messages"] for c in getattr(m, "tool_calls", [])]
    assert edit in made and len(made) == 3


def test_unusable_answers_ask_again(env, order, cancel_script):
    someone_else = next(o for o in env.tools.db.orders.values() if o.user_id != order.user_id)
    answers = [
        "yes",
        {"decision": "edit"},
        {
            "decision": "edit",
            "arguments": {"order_id": someone_else.order_id, "reason": "no longer needed"},
        },
        {"decision": "approve"},
    ]
    state, requests = run_live(env, cancel_script, answers)
    assert len(requests) == 4
    assert [bool(r["error"]) for r in requests] == [False, True, True, True]
    assert env.tools.db.orders[order.order_id].status == "cancelled"
    assert env.tools.db.orders[someone_else.order_id].status == someone_else.status
    assert len(state["approvals"]) == 1


def test_pending_approval_survives_a_restart(env, order, cancel_script):
    saver = InMemorySaver()
    run_live(env, cancel_script[:3], checkpointer=saver)

    async def resume():
        async with live_graph(env, [DONE], checkpointer=saver) as graph:
            return await graph.ainvoke(Command(resume={"decision": "approve"}), CONFIG)

    assert asyncio.run(resume())["messages"][-1].text == DONE.text
    assert env.tools.db.orders[order.order_id].status == "cancelled"


def test_reversible_write_needs_no_approval(env, order, cancel_script):
    address = {f"address{i}": "x" for i in (1, 2)} | dict.fromkeys(
        ("city", "state", "country", "zip"), "x"
    )
    script = [
        cancel_script[0],
        calls("modify_user_address", user_id=order.user_id, **address),
        DONE,
    ]
    state, requests = run_live(env, script)
    assert requests == []
    assert env.tools.db.users[order.user_id].address.city == "x"
    assert state["approvals"] == []


def test_blocked_call_goes_back_to_the_agent_with_the_reason(env, order, cancel_script):
    early = calls("cancel_pending_order", order_id=order.order_id, reason="no longer needed")
    state, requests = run_live(env, [early, *cancel_script])
    assert [e["rule"] for e in state["guardrail_events"]] == ["customer_not_identified"]
    assert len(requests) == 1  # the corrected attempt still reaches a person


def test_malformed_json_is_repaired_in_history(env):
    broken = AIMessage(
        "", invalid_tool_calls=[{"name": "calculate", "args": "{oops", "id": "c1", "error": "x"}]
    )
    state, _ = run_live(env, [broken, DONE])
    assert state["guardrail_events"][0]["rule"] == "malformed_call"
    assert not any(getattr(m, "invalid_tool_calls", None) for m in state["messages"])


def test_step_limit_hands_over_to_a_human_agent(env):
    script = [calls("calculate", expression=f"{n} + 1") for n in range(50)]
    state, _ = run_live(env, script, max_steps=5)
    assert state["messages"][-1].text == TRANSFER_MESSAGE
    assert state["guardrail_events"][-1]["rule"] == "step_limit"
    calculations = [m for m in state["messages"] if getattr(m, "name", None) == "calculate"]
    assert len(calculations) == 5


def test_long_turns_stay_under_the_recursion_limit(env):
    script = [calls("no_such_tool") for _ in range(50)]
    state, _ = run_live(env, script)
    assert state["messages"][-1].text == TRANSFER_MESSAGE


def test_external_mode_hands_approved_calls_to_the_caller(order):
    """How the benchmark drives the agent: the caller executes tools and sends results back."""
    lookup = calls("find_user_id_by_email", email="a@example.com")
    read = calls("get_order_details", order_id="#W1")
    cancel = calls("cancel_pending_order", order_id="#W1", reason="no longer needed")
    model = ScriptedModel(script=[lookup, read, cancel, DONE])
    graph = build_graph(
        SPEC(Domain.RETAIL),
        model,
        approver=approver(ApprovalMode.ALWAYS),
        checkpointer=InMemorySaver(),
    )

    def send(message):
        return graph.invoke({"messages": [message]}, CONFIG)["messages"][-1]

    assert send(customer()).tool_calls == lookup.tool_calls
    assert send(result(lookup, "ann_1")).tool_calls == read.tool_calls
    record = json.dumps({"order_id": "#W1", "user_id": "ann_1"})
    assert send(result(read, record)).tool_calls == cancel.tool_calls
    assert send(result(cancel, "{}")).text == DONE.text


def test_transfer_sends_the_required_message():
    transfer = calls(ESCALATION_TOOL, summary="needs a person")
    model = ScriptedModel(script=[transfer])
    graph = build_graph(SPEC(Domain.RETAIL), model, approver=approver(ApprovalMode.ALWAYS))
    state = graph.invoke({"messages": [customer(), transfer, result(transfer, "ok")]})
    assert state["messages"][-1].text == TRANSFER_MESSAGE


def test_deny_mode(env, order, cancel_script):
    run_live(env, cancel_script, approver=approver(ApprovalMode.DENY))
    assert env.tools.db.orders[order.order_id].status == "pending"


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        (calls(Verdict.__name__, reason="customer agreed", approve=True), "cancelled"),
        (calls(Verdict.__name__, reason="no confirmation", approve=False), "pending"),
        (AIMessage("I think it is fine"), "pending"),  # no verdict: fail closed
    ],
)
def test_policy_judge(env, order, cancel_script, answer, status):
    judge = ScriptedModel(script=[answer], seen=[])
    state, _ = run_live(env, cancel_script, approver=approver(ApprovalMode.POLICY_JUDGE, judge))
    assert env.tools.db.orders[order.order_id].status == status
    assert state["approvals"][0]["reviewer"] == "judge"
    system, prompt = judge.seen[0]
    assert "Retail agent policy" in system.text
    assert "Proposed action: cancel_pending_order" in prompt.text


def test_human_mode_requires_a_checkpointer():
    with pytest.raises(ValueError, match="checkpointer"):
        build_graph(SPEC(Domain.RETAIL), ScriptedModel(script=[]))
