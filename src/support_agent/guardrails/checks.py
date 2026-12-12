"""The guardrail rules. Each returns a Block explaining the problem to the agent, or None."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator
from langchain_core.messages import AIMessage, AnyMessage

from support_agent.domains import DomainSpec, Effect
from support_agent.guardrails.history import (
    Outcome,
    call_records,
    current_turn,
    customer_facts,
)

# The same call may run twice without anything changing in between. The benchmark's own reference
# solutions repeat lookups, so one repeat has to be allowed.
MAX_IDENTICAL_CALLS = 2


@dataclass(frozen=True)
class Block:
    rule: str
    feedback: str


def check_tool_calls(messages: Sequence[AnyMessage], spec: DomainSpec) -> Block | None:
    """Check the tool calls in the last message. The first failing rule wins."""
    *history, last = messages
    assert isinstance(last, AIMessage)
    if last.invalid_tool_calls:
        return Block("malformed_call", "The tool arguments were not valid JSON. Send them again.")
    if len(last.tool_calls) > 1:
        return Block(
            "one_call_at_a_time",
            "Policy allows one tool call at a time. None of these ran. Send only the next one.",
        )
    call = last.tool_calls[0]
    name, arguments = call["name"], call["args"]
    return (
        _check_schema(name, arguments, spec)
        or _check_repeats(name, arguments, history, spec)
        or _check_customer(name, arguments, history, spec)
    )


def _check_schema(name: str, arguments: dict[str, Any], spec: DomainSpec) -> Block | None:
    if name not in spec.tools:
        return Block("unknown_tool", f"There is no tool named {name!r}.")
    parameters = spec.tools[name].parameters
    problems = [e.message for e in Draft202012Validator(parameters).iter_errors(arguments)]
    if unknown := arguments.keys() - parameters.get("properties", {}).keys():
        problems.append(f"unknown arguments: {sorted(unknown)}")
    if problems:
        return Block("invalid_arguments", f"Invalid arguments for {name}: " + "; ".join(problems))
    return None


def _check_repeats(
    name: str, arguments: dict[str, Any], history: Sequence[AnyMessage], spec: DomainSpec
) -> Block | None:
    turn = current_turn(history)
    identical = 0
    for record in call_records(history):
        if record.turn != turn or record.outcome is Outcome.BLOCKED:
            continue
        same = record.name == name and record.arguments == arguments
        is_write = spec.tools[record.name].effect is not Effect.NONE
        if same and is_write and record.outcome in (Outcome.OK, Outcome.DENIED):
            done = "already succeeded" if record.outcome is Outcome.OK else "was already refused"
            return Block(
                "repeated_write",
                f"This exact {name} call {done} since the customer last spoke. "
                "Do not repeat it. Reply to the customer instead.",
            )
        if same:
            identical += 1
        elif is_write and record.outcome is Outcome.OK:
            identical = 0  # something changed, so looking again is reasonable
    if identical >= MAX_IDENTICAL_CALLS:
        return Block(
            "repeated_call",
            f"This exact {name} call already ran {identical} times and nothing has changed. "
            "Use the earlier result, try something different, or reply to the customer.",
        )
    return None


def _check_customer(
    name: str, arguments: dict[str, Any], history: Sequence[AnyMessage], spec: DomainSpec
) -> Block | None:
    """Writes may only touch the identified customer's own records."""
    if spec.tools[name].effect is Effect.NONE:
        return None
    facts = customer_facts(history, spec.domain)
    if not facts.customer_ids:
        return Block(
            "customer_not_identified",
            f"Identify the customer with a lookup tool before calling {name}.",
        )
    owner = arguments.get("user_id") or arguments.get("customer_id")
    if owner is None:
        record_id = arguments.get("order_id") or arguments.get("reservation_id")
        owner = facts.owners.get(record_id)
        if owner is None:
            return Block(
                "record_not_checked",
                f"Look up {record_id} and check its details before calling {name}.",
            )
    if owner not in facts.customer_ids:
        return Block(
            "wrong_customer",
            f"{name} targets a different customer's record. You may only act for the customer "
            "identified in this conversation.",
        )
    return None
