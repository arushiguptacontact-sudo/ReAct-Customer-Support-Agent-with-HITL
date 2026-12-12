import asyncio
import json
import socket
import subprocess
import sys
import time

import httpx
import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.shared.memory import create_connected_server_and_client_session

from support_agent.domains import Domain, load_environment
from support_agent.mcp_server.server import create_server

SERVER = "support_agent.mcp_server.server"
CANCEL_REASON = "no longer needed"


def pending_order(env):
    return next(o for o in env.tools.db.orders.values() if o.status == "pending")


def call(env, name, arguments, domain=Domain.RETAIL):
    async def run():
        async with create_connected_server_and_client_session(create_server(domain, env)) as client:
            return await client.call_tool(name, arguments)

    return asyncio.run(run())


@pytest.mark.parametrize("domain", list(Domain))
def test_lists_the_same_tools_and_schemas_as_the_benchmark(domain):
    env = load_environment(domain)

    async def run():
        async with create_connected_server_and_client_session(create_server(domain, env)) as client:
            return (await client.list_tools()).tools

    served = {t.name: (t.description, t.inputSchema) for t in asyncio.run(run())}
    expected = [t.openai_schema["function"] for t in env.get_tools()]
    assert served == {f["name"]: (f["description"], f["parameters"]) for f in expected}


def test_read_returns_the_record():
    env = load_environment(Domain.RETAIL)
    order = pending_order(env)
    result = call(env, "get_order_details", {"order_id": order.order_id})
    assert not result.isError
    assert json.loads(result.content[0].text)["user_id"] == order.user_id


def test_write_changes_the_database():
    env = load_environment(Domain.RETAIL)
    order = pending_order(env)
    result = call(
        env, "cancel_pending_order", {"order_id": order.order_id, "reason": CANCEL_REASON}
    )
    assert not result.isError
    assert env.tools.db.orders[order.order_id].status == "cancelled"


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_order_details", {"order_id": "#W0"}),  # tau2 raises: no such order
        ("cancel_pending_order", {"order_id": "#W0"}),  # missing required argument
        ("delete_everything", {}),  # no such tool
    ],
)
def test_bad_calls_return_errors_and_change_nothing(name, arguments):
    env = load_environment(Domain.RETAIL)
    before = env.get_db_hash()
    assert call(env, name, arguments).isError
    assert env.get_db_hash() == before


def test_langchain_client_over_stdio():
    """The path the live agent uses: a separate server process, loaded as LangChain tools."""
    client = MultiServerMCPClient(
        {
            "retail": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", SERVER, "--domain", "retail"],
            }
        }
    )

    async def run():
        tools = {t.name: t for t in await client.get_tools()}
        return tools, await tools["calculate"].ainvoke({"expression": "2 + 2"})

    tools, result = asyncio.run(run())
    assert "4.0" in str(result)
    assert tools["cancel_pending_order"].metadata["destructiveHint"] is True
    assert tools["get_order_details"].metadata["readOnlyHint"] is True


def test_http_keeps_state_between_calls_and_rejects_foreign_hosts():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-m", SERVER, "--domain=retail", "--transport=http", f"--port={port}"],
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/mcp/"
    order_id = pending_order(load_environment(Domain.RETAIL)).order_id
    client = MultiServerMCPClient({"retail": {"transport": "streamable_http", "url": url}})

    async def run():
        tools = {t.name: t for t in await client.get_tools()}
        await tools["cancel_pending_order"].ainvoke({"order_id": order_id, "reason": CANCEL_REASON})
        return await tools["get_order_details"].ainvoke({"order_id": order_id})

    try:
        for _ in range(120):
            try:
                httpx.get(url)
                break
            except httpx.TransportError:
                assert process.poll() is None, "server exited early"
                time.sleep(0.25)
        assert "cancelled" in str(asyncio.run(run()))
        foreign = httpx.post(url, headers={"Host": "evil.example"}, json={})
        assert foreign.status_code == 421
    finally:
        process.terminate()
        process.wait(timeout=10)
