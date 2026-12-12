"""Connect to the MCP tool servers."""

import sys
from collections.abc import Sequence
from contextlib import AsyncExitStack

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from support_agent.config import Settings
from support_agent.domains import Domain


async def connect_tools(
    stack: AsyncExitStack, domains: Sequence[Domain], settings: Settings
) -> dict[Domain, list[BaseTool]]:
    """Start one tool server per domain and keep each connected until `stack` closes."""
    client = MultiServerMCPClient(
        {
            domain.value: {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "support_agent.mcp_server.server", "--domain", domain.value],
                # Keys set in this process's environment are not passed on: the tool server
                # needs none.
                "env": {"TAU2_DATA_DIR": str(settings.tau2_data_dir)},
            }
            for domain in domains
        }
    )
    tools = {}
    for domain in domains:
        # One long-lived session: a new one per call would start a new process, and with it a
        # fresh copy of the database.
        session = await stack.enter_async_context(client.session(domain.value))
        tools[domain] = await load_mcp_tools(session)
    return tools
