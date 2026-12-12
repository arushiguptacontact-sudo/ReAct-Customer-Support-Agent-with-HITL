"""Run the Temporal worker.

    uv run --extra temporal python -m support_agent.temporal.worker

Run one worker: the sample customer database lives in its tool servers' memory.
"""

import asyncio
from contextlib import AsyncExitStack

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Worker
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner, SandboxRestrictions

from support_agent.config import get_settings
from support_agent.domains import Domain
from support_agent.llm import get_llm
from support_agent.mcp_server.client import connect_tools
from support_agent.temporal.activities import AgentActivities
from support_agent.temporal.models import TASK_QUEUE
from support_agent.temporal.workflow import ConversationWorkflow
from support_agent.tracing import shutdown_tracing, start_tracing_if_available

# Temporal re-imports workflow code in a sandbox that forbids clocks and files, which this package's
# settings and logging setup use. The workflow itself only uses Temporal's own clock and waits.
WORKFLOW_RUNNER = SandboxedWorkflowRunner(
    restrictions=SandboxRestrictions.default.with_passthrough_modules("support_agent")
)


def make_worker(client: Client, activities: AgentActivities) -> Worker:
    return Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ConversationWorkflow],
        activities=[activities.think, activities.act],
        workflow_runner=WORKFLOW_RUNNER,
    )


async def serve() -> None:
    settings = get_settings()
    client = await Client.connect(settings.temporal_address, data_converter=pydantic_data_converter)
    domains = [Domain(name) for name in settings.domain_names]
    async with AsyncExitStack() as stack:
        tools = await connect_tools(stack, domains, settings)
        activities = AgentActivities(tools, lambda model: get_llm(model, settings), settings)
        print(f"Worker ready on {settings.temporal_address}, queue {TASK_QUEUE}", flush=True)
        await make_worker(client, activities).run()


def main() -> None:
    start_tracing_if_available(get_settings())
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass
    finally:
        shutdown_tracing()


if __name__ == "__main__":
    main()
