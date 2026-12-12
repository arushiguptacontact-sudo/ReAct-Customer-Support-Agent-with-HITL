"""MCP server exposing one tau2 domain's agent tools.

    uv run python -m support_agent.mcp_server.server --domain retail
    uv run python -m support_agent.mcp_server.server --domain retail --transport http

This uses the SDK's low-level server so clients see exactly the tool schemas tau2 gives the
agent in the benchmark. The database lives in memory: every client of one server process shares
it, and restarting the process resets it.

The server does not enforce approval. It only labels irreversible tools; the agent's guardrails
decide whether a call may go ahead.
"""

import argparse
import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator
from typing import Any

import mcp.types as types
import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.routing import Mount
from tau2.data_model.message import ToolCall
from tau2.environment.environment import Environment

from support_agent.domains import Domain, Effect, load_environment, tool_effects


def create_server(domain: Domain, env: Environment | None = None) -> Server:
    """Build a server for `domain`. Pass `env` to share or inspect the database."""
    environment = env or load_environment(domain)
    effects = tool_effects(environment, domain)
    tools = [
        _to_mcp_tool(tool.openai_schema["function"], effects) for tool in environment.get_tools()
    ]
    server: Server = Server(f"tau2-{domain}")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return tools

    # The SDK checks arguments against the tool's schema before calling this.
    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        # get_response is synchronous, so calls run one at a time and cannot interleave writes.
        response = environment.get_response(
            ToolCall(id=str(uuid.uuid4()), name=name, arguments=arguments, requestor="assistant")
        )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=response.content or "")],
            isError=response.error,
        )

    return server


def _to_mcp_tool(function: dict[str, Any], effects: dict[str, Effect]) -> types.Tool:
    effect = effects[function["name"]]
    return types.Tool(
        name=function["name"],
        description=function["description"],
        inputSchema=function["parameters"],
        annotations=types.ToolAnnotations(
            readOnlyHint=effect is Effect.NONE,
            destructiveHint=effect is Effect.IRREVERSIBLE,
            openWorldHint=False,
        ),
    )


async def run_stdio(server: Server) -> None:
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def create_http_app(server: Server, host: str, port: int) -> Starlette:
    """ASGI app serving MCP at /mcp. There is no authentication, so keep it on a private host."""
    allowed = [f"{name}:{port}" for name in {host, "localhost", "127.0.0.1"}]
    manager = StreamableHTTPSessionManager(
        app=server,
        # Reject other Host headers so a web page cannot reach this via DNS rebinding.
        security_settings=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed,
            allowed_origins=[f"http://{name}" for name in allowed],
        ),
    )

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        async with manager.run():
            yield

    return Starlette(routes=[Mount("/mcp", app=manager.handle_request)], lifespan=lifespan)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a tau2 domain's tools over MCP")
    parser.add_argument("--domain", type=Domain, choices=list(Domain), required=True)
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()

    server = create_server(args.domain)
    if args.transport == "stdio":
        asyncio.run(run_stdio(server))
    else:
        uvicorn.run(create_http_app(server, args.host, args.port), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
