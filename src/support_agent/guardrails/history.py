"""Facts about a conversation, worked out only from its messages.

Nothing here trusts what the customer or the model *says*. Who the customer is and what they own
come from successful tool results.
"""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from support_agent.domains import ESCALATION_TOOL, Domain

# Tools whose success identifies the customer, per each domain's policy.
IDENTITY_TOOLS = {
    Domain.RETAIL: {"find_user_id_by_email", "find_user_id_by_name_zip"},
    Domain.AIRLINE: {"get_user_details"},
    Domain.TELECOM: {"get_customer_by_phone", "get_customer_by_id", "get_customer_by_name"},
}


class Outcome(StrEnum):
    OK = "ok"
    ERROR = "error"  # ran, and the tool reported an error
    DENIED = "denied"  # a reviewer refused it
    BLOCKED = "blocked"  # a guardrail refused it


@dataclass(frozen=True)
class CallRecord:
    name: str
    arguments: dict[str, Any]
    outcome: Outcome
    text: str
    turn: int  # how many customer messages came before it


@dataclass
class CustomerFacts:
    customer_ids: set[str] = field(default_factory=set)
    owners: dict[str, str] = field(default_factory=dict)  # order or reservation id -> customer id


def refusal(tool_call_id: str, name: str, outcome: Outcome, text: str) -> ToolMessage:
    """A reply to a tool call that was stopped before it ran."""
    return ToolMessage(
        content=text,
        tool_call_id=tool_call_id,
        name=name,
        status="error",
        artifact={"refused": outcome.value},
    )


def interrupted(tool_call_id: str, name: str) -> ToolMessage:
    """A reply to a tool call that was cut off, so its result is unknown."""
    return ToolMessage(
        content="This call was interrupted, so it is not known whether it took effect. "
        "Look up the record to check before trying again.",
        tool_call_id=tool_call_id,
        name=name,
        status="error",
    )


def call_records(messages: Sequence[AnyMessage]) -> Iterator[CallRecord]:
    """Every answered tool call, in order."""
    turn = 0
    pending: dict[str | None, Any] = {}
    for message in messages:
        if isinstance(message, HumanMessage):
            turn += 1
        elif isinstance(message, AIMessage):
            # Reset each time: some providers reuse ids such as "call_0" across messages.
            pending = {call["id"]: call for call in message.tool_calls}
        elif isinstance(message, ToolMessage) and (call := pending.get(message.tool_call_id)):
            yield CallRecord(call["name"], call["args"], _outcome(message), message.text, turn)


def _outcome(message: ToolMessage) -> Outcome:
    if isinstance(message.artifact, dict) and "refused" in message.artifact:
        return Outcome(message.artifact["refused"])
    return Outcome.ERROR if message.status == "error" else Outcome.OK


def current_turn(messages: Sequence[AnyMessage]) -> int:
    return sum(isinstance(m, HumanMessage) for m in messages)


def steps_this_turn(messages: Sequence[AnyMessage]) -> int:
    """Model replies since the customer last spoke."""
    steps = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        steps += isinstance(message, AIMessage)
    return steps


def was_transferred(messages: Sequence[AnyMessage]) -> bool:
    return any(
        r.name == ESCALATION_TOOL and r.outcome is Outcome.OK for r in call_records(messages)
    )


def customer_facts(messages: Sequence[AnyMessage], domain: Domain) -> CustomerFacts:
    """The customer this conversation is about, and which records belong to whom.

    The first successful identity lookup fixes the customer: policy allows one per conversation.
    """
    facts = CustomerFacts()
    for record in call_records(messages):
        if record.outcome is not Outcome.OK:
            continue
        data = _parse(record.text)
        if not facts.customer_ids and record.name in IDENTITY_TOOLS[domain]:
            facts.customer_ids = _customer_ids(data)
        if isinstance(data, dict) and (owner := data.get("user_id")):
            for key in ("order_id", "reservation_id"):
                if key in data:
                    facts.owners[data[key]] = owner
            for key in ("orders", "reservations"):
                facts.owners.update(dict.fromkeys(data.get(key) or [], owner))
    return facts


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _customer_ids(data: Any) -> set[str]:
    if isinstance(data, str):
        return {data}
    rows = data if isinstance(data, list) else [data]
    ids = (row.get("user_id") or row.get("customer_id") for row in rows if isinstance(row, dict))
    return {i for i in ids if i}
