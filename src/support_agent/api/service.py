"""Live conversations: runs the graph, saves its state, and tracks what is waiting for a person.

Conversation state is in SQLite, so a pending approval survives a restart. The tau2 customer
database is not: it lives in the MCP server's memory and resets when the API restarts. Locks are
in memory too, so run one API process per database file.
"""

import asyncio
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from openinference.instrumentation import using_attributes
from pydantic import BaseModel

from support_agent.config import ApprovalMode, Settings
from support_agent.domains import Domain, load_spec
from support_agent.graph.approval import ApprovalDecision, ApprovalRequest, make_approver
from support_agent.graph.build import build_graph
from support_agent.guardrails.history import interrupted
from support_agent.mcp_server.client import connect_tools


class ThreadNotFoundError(Exception):
    pass


class ConflictError(Exception):
    """The conversation is not in a state that allows the request."""


class UnusableDecisionError(Exception):
    """The reviewer's answer was refused. The action is still waiting."""


class ChatLine(BaseModel):
    role: Literal["customer", "agent"]
    text: str


class Thread(BaseModel):
    """What the customer may see. It says that a review is pending, not what is in it."""

    thread_id: str
    domain: Domain
    status: Literal["replied", "pending_approval", "working"]
    messages: list[ChatLine]


class PendingApproval(BaseModel):
    """What a reviewer sees."""

    thread_id: str
    request: ApprovalRequest


class ConversationService:
    def __init__(self, graphs: dict[Domain, CompiledStateGraph], saver: AsyncSqliteSaver) -> None:
        self._graphs = graphs
        self._saver = saver
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    @property
    def domains(self) -> list[Domain]:
        return list(self._graphs)

    async def start(self, domain: Domain, text: str, owner: str | None = None) -> Thread:
        if domain not in self._graphs:
            raise ThreadNotFoundError(f"The {domain} domain is not being served")
        thread_id = str(uuid.uuid4())
        await self._execute(
            "INSERT INTO threads (id, domain, pending, owner) VALUES (?, ?, 0, ?)",
            thread_id,
            domain.value,
            owner,
        )
        return await self.send(thread_id, text)

    async def check_owner(self, thread_id: str, owner: str | None) -> None:
        """Act as if another customer's conversation does not exist."""
        rows = await self._fetch("SELECT owner FROM threads WHERE id = ?", thread_id)
        if not rows or rows[0][0] != owner:
            raise ThreadNotFoundError(f"No conversation {thread_id}")

    async def send(self, thread_id: str, text: str) -> Thread:
        domain = await self._domain(thread_id)
        async with self._locks[thread_id]:
            if await self._pending(thread_id, domain):
                raise ConflictError(
                    "An action is waiting for review. Try again once it is decided."
                )
            await self._close_interrupted_calls(thread_id, domain)
            return await self._run(thread_id, domain, {"messages": [HumanMessage(text)]})

    async def decide(self, thread_id: str, request_id: str, decision: ApprovalDecision) -> Thread:
        domain = await self._domain(thread_id)
        # The lock makes a second reviewer wait, then find that the action is already decided.
        async with self._locks[thread_id]:
            pending = await self._pending(thread_id, domain)
            if pending is None or pending.id != request_id:
                raise ConflictError("That action is no longer waiting for review.")
            thread = await self._run(thread_id, domain, Command(resume=decision.model_dump()))
            again = await self._pending(thread_id, domain)
            if again and again.id == request_id and again.error:
                raise UnusableDecisionError(again.error)
            return thread

    async def get(self, thread_id: str) -> Thread:
        thread = await self._thread(thread_id, await self._domain(thread_id))
        # Mid-turn, for example while the agent answers after a review, nothing is pending yet
        # the reply is not written. Say so, or a client polling for the reply would stop early.
        if self._locks[thread_id].locked() and thread.status == "replied":
            thread.status = "working"
        return thread

    async def pending(self) -> list[PendingApproval]:
        rows = await self._fetch("SELECT id, domain FROM threads WHERE pending = 1")
        requests = [(i, await self._pending(i, Domain(domain))) for i, domain in rows]
        return [PendingApproval(thread_id=i, request=r) for i, r in requests if r]

    async def _run(self, thread_id: str, domain: Domain, graph_input: Any) -> Thread:
        try:
            with using_attributes(session_id=thread_id, metadata={"domain": domain.value}):
                await self._graphs[domain].ainvoke(graph_input, _config(thread_id))
        finally:
            waiting = await self._pending(thread_id, domain) is not None
            await self._execute("UPDATE threads SET pending = ? WHERE id = ?", waiting, thread_id)
        return await self._thread(thread_id, domain)

    async def _thread(self, thread_id: str, domain: Domain) -> Thread:
        waiting = await self._pending(thread_id, domain) is not None
        return Thread(
            thread_id=thread_id,
            domain=domain,
            status="pending_approval" if waiting else "replied",
            messages=[line for m in await self._messages(thread_id, domain) for line in _line(m)],
        )

    async def _messages(self, thread_id: str, domain: Domain) -> list[AnyMessage]:
        state = await self._graphs[domain].aget_state(_config(thread_id))
        return state.values.get("messages", [])

    async def _pending(self, thread_id: str, domain: Domain) -> ApprovalRequest | None:
        state = await self._graphs[domain].aget_state(_config(thread_id))
        return (
            ApprovalRequest.model_validate(state.interrupts[0].value) if state.interrupts else None
        )

    async def _close_interrupted_calls(self, thread_id: str, domain: Domain) -> None:
        """Answer a tool call that a crash left open, since models reject an unanswered call.

        It is not run again, because a write may already have gone through.
        """
        messages = await self._messages(thread_id, domain)
        if messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls:
            answers = [interrupted(c["id"], c["name"]) for c in messages[-1].tool_calls]
            await self._graphs[domain].aupdate_state(
                _config(thread_id), {"messages": answers}, as_node="tools"
            )

    async def _domain(self, thread_id: str) -> Domain:
        rows = await self._fetch("SELECT domain FROM threads WHERE id = ?", thread_id)
        if not rows or Domain(rows[0][0]) not in self._graphs:
            raise ThreadNotFoundError(f"No conversation {thread_id}")
        return Domain(rows[0][0])

    async def _fetch(self, sql: str, *values: Any) -> list[Any]:
        async with self._saver.lock, self._saver.conn.execute(sql, values) as cursor:
            return list(await cursor.fetchall())

    async def _execute(self, sql: str, *values: Any) -> None:
        async with self._saver.lock:
            await self._saver.conn.execute(sql, values)
            await self._saver.conn.commit()


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _line(message: AnyMessage) -> list[ChatLine]:
    if isinstance(message, HumanMessage):
        return [ChatLine(role="customer", text=message.text)]
    if isinstance(message, AIMessage) and message.text:
        return [ChatLine(role="agent", text=message.text)]
    return []


@asynccontextmanager
async def open_service(
    settings: Settings, make_model: Callable[[str], BaseChatModel]
) -> AsyncIterator[ConversationService]:
    """Start one MCP tool server per domain and keep each connected until shutdown."""
    domains = [Domain(name) for name in settings.domain_names]
    settings.api_db_path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        saver = await stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(settings.api_db_path))
        )
        await saver.setup()
        await saver.conn.execute(
            "CREATE TABLE IF NOT EXISTS threads "
            "(id TEXT PRIMARY KEY, domain TEXT NOT NULL, pending INTEGER NOT NULL, owner TEXT)"
        )
        async with saver.conn.execute("PRAGMA table_info(threads)") as cursor:
            columns = [row[1] for row in await cursor.fetchall()]
        if "owner" not in columns:  # a database from before logins
            await saver.conn.execute("ALTER TABLE threads ADD COLUMN owner TEXT")
        await saver.conn.commit()

        graphs = {}
        for domain, tools in (await connect_tools(stack, domains, settings)).items():
            spec = load_spec(domain)
            judge = None
            if settings.approval_mode is ApprovalMode.POLICY_JUDGE:
                judge = make_model(settings.judge_model)
            graphs[domain] = build_graph(
                spec,
                make_model(settings.agent_model),
                tools=tools,
                approver=make_approver(settings.approval_mode, spec, judge),
                checkpointer=saver,
            )
        yield ConversationService(graphs, saver)
