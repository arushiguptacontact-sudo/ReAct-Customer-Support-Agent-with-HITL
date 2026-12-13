"""The API with real MCP server processes and a real SQLite file. Only the model is scripted."""

import asyncio
from contextlib import contextmanager
from functools import cache

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from helpers import ScriptedModel, calls
from langchain_core.messages import AIMessage, ToolMessage

from support_agent.api.app import create_app
from support_agent.domains import Domain, load_environment

KEY = {"X-Reviewer-Key": "reviewer-secret"}
DONE = AIMessage("All done.")


@cache
def pending_orders():
    env = load_environment(Domain.RETAIL)
    orders = [o for o in env.tools.db.orders.values() if o.status == "pending"]
    return [(o, env.tools.db.users[o.user_id].email) for o in orders]


def cancel_script(index=0):
    order, email = pending_orders()[index]
    return [
        calls("find_user_id_by_email", email=email),
        calls("get_order_details", order_id=order.order_id),
        calls("cancel_pending_order", order_id=order.order_id, reason="no longer needed"),
    ]


def read_order(index=0):
    return calls("get_order_details", order_id=pending_orders()[index][0].order_id)


class FailingModel(ScriptedModel):
    """Raises any exception found in the script."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if isinstance(self.script[0], Exception):
            raise self.script.pop(0)
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.fixture
def serve(make_settings, tmp_path):
    @contextmanager
    def _serve(script, **overrides):
        settings = make_settings(
            **{
                "api_domains": "retail",
                "api_db_path": tmp_path / "threads.sqlite",
                "reviewer_api_key": "reviewer-secret",
                "tracing_enabled": False,
                **overrides,
            }
        )
        model = FailingModel(script=script, seen=[])
        with TestClient(create_app(settings, lambda _: model)) as client:
            client.model = model
            yield client

    return _serve


def start(client, message="Cancel my order"):
    response = client.post("/chat", json={"domain": "retail", "message": message})
    assert response.status_code == 200, response.text
    return response.json()


def review(client, thread, decision, request_id=None, headers=KEY, **extra):
    if request_id is None:
        waiting = client.get("/approvals", headers=KEY).json()
        request_id = next(
            w["request"]["id"] for w in waiting if w["thread_id"] == thread["thread_id"]
        )
    body = {"request_id": request_id, "decision": decision, "reviewer": "sam", **extra}
    return client.post(f"/threads/{thread['thread_id']}/approve", json=body, headers=headers)


def last_tool_result(client):
    return next(m.text for m in reversed(client.model.seen[-1]) if isinstance(m, ToolMessage))


def test_approve_runs_the_action(serve):
    with serve([*cancel_script(), read_order(), DONE]) as client:
        thread = start(client)
        assert thread["status"] == "pending_approval"
        [waiting] = client.get("/approvals", headers=KEY).json()
        assert waiting["request"]["tool"] == "cancel_pending_order"
        response = review(client, thread, "approve")
        assert response.status_code == 200
        assert response.json()["status"] == "replied"
        assert response.json()["messages"][-1] == {"role": "agent", "text": DONE.text}
        assert '"status": "cancelled"' in last_tool_result(client)
        assert client.get("/approvals", headers=KEY).json() == []


def test_deny_leaves_the_order_alone(serve):
    with serve([*cancel_script(), read_order(), DONE]) as client:
        thread = start(client)
        assert review(client, thread, "deny", reason="Fraud check").status_code == 200
        assert '"status": "pending"' in last_tool_result(client)
        assert any("Fraud check" in m.text for m in client.model.seen[-1])


def test_edit_is_checked_and_a_bad_edit_keeps_waiting(serve):
    order, _ = pending_orders()[0]
    other = next(o for o, _ in pending_orders() if o.user_id != order.user_id)
    with serve([*cancel_script(), read_order(), DONE]) as client:
        thread = start(client)
        bad = {"order_id": other.order_id, "reason": "no longer needed"}
        response = review(client, thread, "edit", arguments=bad)
        assert response.status_code == 422
        assert other.order_id in response.json()["detail"]
        assert len(client.get("/approvals", headers=KEY).json()) == 1
        good = {"order_id": order.order_id, "reason": "ordered by mistake"}
        assert review(client, thread, "edit", arguments=good).status_code == 200
        assert "ordered by mistake" in last_tool_result(client)


def test_customer_cannot_approve_or_see_the_review(serve):
    with serve([*cancel_script(), DONE]) as client:
        thread = start(client)
        request_id = client.get("/approvals", headers=KEY).json()[0]["request"]["id"]
        for headers in ({}, {"X-Reviewer-Key": "wrong"}):
            assert client.get("/approvals", headers=headers).status_code == 401
            assert review(client, thread, "approve", request_id, headers).status_code == 401
        seen = client.get(f"/threads/{thread['thread_id']}").json()
        assert seen["status"] == "pending_approval"
        assert "cancel_pending_order" not in str(seen)


def test_reviews_are_off_without_a_key(serve):
    with serve([], reviewer_api_key=None) as client:
        assert client.get("/approvals", headers=KEY).status_code == 503


def test_an_action_can_only_be_decided_once(serve):
    with serve([*cancel_script(), DONE]) as client:
        thread = start(client)
        request_id = client.get("/approvals", headers=KEY).json()[0]["request"]["id"]
        assert review(client, thread, "approve", "some-other-action").status_code == 409
        assert review(client, thread, "approve", request_id).status_code == 200
        assert review(client, thread, "approve", request_id).status_code == 409


def test_simultaneous_reviews_apply_one(serve):
    with serve([*cancel_script(), DONE]) as client:
        thread = start(client)
        request_id = client.get("/approvals", headers=KEY).json()[0]["request"]["id"]
        body = {"request_id": request_id, "decision": "approve", "reviewer": "sam"}

        async def both():
            transport = httpx.ASGITransport(client.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                url = f"/threads/{thread['thread_id']}/approve"
                return await asyncio.gather(
                    *(http.post(url, json=body, headers=KEY) for _ in range(2))
                )

        responses = client.portal.call(both)
        assert sorted(r.status_code for r in responses) == [200, 409]


def test_status_says_working_while_the_agent_is_mid_turn(serve):
    """A page polling for the reply must not stop while the agent is still writing it."""
    with serve([AIMessage("Hi")]) as client:
        thread = start(client)
        url = f"/threads/{thread['thread_id']}"
        assert client.get(url).json()["status"] == "replied"
        lock = client.app.state.service._locks[thread["thread_id"]]
        client.portal.call(lock.acquire)
        try:
            assert client.get(url).json()["status"] == "working"
        finally:
            lock.release()
        assert client.get(url).json()["status"] == "replied"


def test_customer_must_wait_for_the_review(serve):
    with serve([*cancel_script(), DONE, AIMessage("Anything else?")]) as client:
        thread = start(client)
        more = {"thread_id": thread["thread_id"], "message": "hello?"}
        assert client.post("/chat", json=more).status_code == 409
        review(client, thread, "approve")
        assert client.post("/chat", json=more).json()["messages"][-1]["text"] == "Anything else?"


def test_pending_approval_survives_a_restart(serve):
    with serve(cancel_script()) as client:
        thread = start(client)
    with serve([read_order(), DONE]) as client:
        assert client.get(f"/threads/{thread['thread_id']}").json()["status"] == "pending_approval"
        assert review(client, thread, "approve").status_code == 200
        assert '"status": "cancelled"' in last_tool_result(client)


def test_conversations_are_separate(serve):
    with serve([*cancel_script(0), AIMessage("Hello!"), DONE]) as client:
        first, second = start(client), start(client, "hi")
        assert second["status"] == "replied"
        assert len(second["messages"]) == 2
        assert review(client, first, "approve").status_code == 200


def test_model_failure_is_reported_and_the_conversation_recovers(serve):
    down = openai.APIConnectionError(request=httpx.Request("POST", "http://model"))
    with serve([AIMessage("Hi"), down, DONE]) as client:
        thread = start(client)
        body = {"thread_id": thread["thread_id"], "message": "cancel it"}
        assert client.post("/chat", json=body).status_code == 502
        assert client.post("/chat", json=body).json()["messages"][-1]["text"] == DONE.text


def test_a_call_cut_off_by_a_crash_is_closed_not_repeated(serve):
    lookup = read_order()
    with serve([AIMessage("Hi"), DONE]) as client:
        thread = start(client)
        service = client.app.state.service
        config = {"configurable": {"thread_id": thread["thread_id"]}}
        graph = service._graphs[Domain.RETAIL]

        async def crash():  # the state left behind if the process dies while a tool runs
            await graph.aupdate_state(config, {"messages": [lookup]}, as_node="agent")

        client.portal.call(crash)
        body = {"thread_id": thread["thread_id"], "message": "still there?"}
        assert client.post("/chat", json=body).status_code == 200
        assert "not known whether it took effect" in last_tool_result(client)


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"message": "hi"}, 422),
        ({"message": "hi", "domain": "retail", "thread_id": "x"}, 422),
        ({"message": "", "domain": "retail"}, 422),
        ({"message": "hi", "thread_id": "missing"}, 404),
        ({"message": "hi", "domain": "airline"}, 404),  # not served here
    ],
)
def test_bad_chat_requests(serve, body, status):
    with serve([]) as client:
        assert client.post("/chat", json=body).status_code == status
