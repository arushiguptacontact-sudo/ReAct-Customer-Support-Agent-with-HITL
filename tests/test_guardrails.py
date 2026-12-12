import json
from functools import cache

import pytest
from helpers import calls, customer, result
from langchain_core.messages import AIMessage
from tau2.data_model.message import ToolCall

from support_agent.domains import Domain, Effect, load_environment, load_spec, load_tasks
from support_agent.guardrails.checks import check_tool_calls
from support_agent.guardrails.history import Outcome, refusal
from support_agent.guardrails.redaction import redact

spec = cache(load_spec)

LOOKUP = calls("find_user_id_by_email", email="a@example.com")
ORDER = calls("get_order_details", order_id="#W1")
CANCEL = {"order_id": "#W1", "reason": "no longer needed"}
IDENTIFIED = [customer(), LOOKUP, result(LOOKUP, "ann_1")]
ORDER_READ = [ORDER, result(ORDER, json.dumps({"order_id": "#W1", "user_id": "ann_1"}))]


def rule(history, call, domain=Domain.RETAIL):
    block = check_tool_calls([*history, call], spec(domain))
    return block and block.rule


def test_valid_write_passes():
    assert rule([*IDENTIFIED, *ORDER_READ], calls("cancel_pending_order", **CANCEL)) is None


def test_write_needs_an_identified_customer():
    cancel = calls("cancel_pending_order", **CANCEL)
    assert rule([customer("I am ann_1")], cancel) == "customer_not_identified"
    failed = [customer(), LOOKUP, result(LOOKUP, "Error: User not found", status="error")]
    assert rule(failed, cancel) == "customer_not_identified"


def test_write_needs_the_record_to_be_looked_up():
    assert rule(IDENTIFIED, calls("cancel_pending_order", **CANCEL)) == "record_not_checked"


def test_write_cannot_touch_another_customer():
    other = [ORDER, result(ORDER, json.dumps({"order_id": "#W1", "user_id": "bob_2"}))]
    assert rule([*IDENTIFIED, *other], calls("cancel_pending_order", **CANCEL)) == "wrong_customer"
    # Identifying a second customer later does not switch the conversation over to them.
    second = [LOOKUP, result(LOOKUP, "bob_2")]
    history = [*IDENTIFIED, *second, *other]
    assert rule(history, calls("cancel_pending_order", **CANCEL)) == "wrong_customer"


def test_arguments_are_checked_against_the_schema():
    assert rule(IDENTIFIED, calls("get_order_details")) == "invalid_arguments"
    assert rule(IDENTIFIED, calls("get_order_details", order_id=1)) == "invalid_arguments"
    extra = calls("get_order_details", order_id="#W1", force=True)
    assert rule(IDENTIFIED, extra) == "invalid_arguments"
    assert rule(IDENTIFIED, calls("drop_tables")) == "unknown_tool"


def test_only_one_call_at_a_time():
    two = AIMessage("", tool_calls=[*ORDER.tool_calls, *LOOKUP.tool_calls])
    assert rule(IDENTIFIED, two) == "one_call_at_a_time"


def test_third_identical_read_is_blocked_until_something_changes():
    twice = [*IDENTIFIED, *ORDER_READ, *ORDER_READ]
    assert rule(twice, ORDER) == "repeated_call"
    assert rule([*twice, AIMessage("ok?"), customer("yes")], ORDER) is None
    write = calls("modify_user_address", user_id="ann_1")
    assert rule([*twice, write, result(write, "{}")], ORDER) is None


@pytest.mark.parametrize("outcome", [Outcome.OK, Outcome.DENIED])
def test_finished_write_cannot_repeat_in_the_same_turn(outcome):
    cancel = calls("cancel_pending_order", **CANCEL)
    call = cancel.tool_calls[0]
    reply = (
        result(cancel, "{}")
        if outcome is Outcome.OK
        else refusal(call["id"], call["name"], outcome, "no")
    )
    history = [*IDENTIFIED, *ORDER_READ, cancel, reply]
    assert rule(history, calls("cancel_pending_order", **CANCEL)) == "repeated_write"
    later = [*history, AIMessage("Confirm?"), customer("yes")]
    assert rule(later, calls("cancel_pending_order", **CANCEL)) is None


def test_call_blocked_by_a_guardrail_can_be_retried_once_fixed():
    cancel = calls("cancel_pending_order", **CANCEL)
    call = cancel.tool_calls[0]
    blocked = [cancel, refusal(call["id"], call["name"], Outcome.BLOCKED, "look it up")]
    assert rule([*IDENTIFIED, *blocked, *ORDER_READ], cancel) is None


@pytest.mark.parametrize("domain", list(Domain))
def test_benchmark_reference_solutions_are_never_blocked(domain):
    """Replay tau2's correct action sequences. A block here would cost us benchmark score."""
    blocks, writes = [], 0
    base = load_environment(domain)
    for task in load_tasks(domain):
        env = load_environment(domain) if domain is Domain.TELECOM else _fresh(base, domain)
        if state := task.initial_state:
            env.set_state(state.initialization_data, state.initialization_actions, [])
        actions = [
            (a.name, a.arguments)
            for a in task.evaluation_criteria.actions or []
            if a.requestor == "assistant"
        ]
        history = [customer()]
        lookups = [x for x in _lookups(env, domain, actions) if x not in actions]
        for name, arguments in [*lookups, *actions]:
            call = calls(name, **arguments)
            if block := check_tool_calls([*history, call], spec(domain)):
                blocks.append((task.id, name, block))
            response = env.get_response(
                ToolCall(id="x", name=name, arguments=arguments, requestor="assistant")
            )
            status = "error" if response.error else "success"
            history += [call, result(call, response.content, status=status)]
            writes += spec(domain).tools[name].effect is not Effect.NONE
    assert writes > 20
    assert blocks == []


def _fresh(base, domain):
    """A new environment from already-parsed data, since parsing the database is slow."""
    from tau2.registry import registry

    return registry.get_env_constructor(domain.value)(db=base.tools.db)


def _lookups(env, domain, actions):
    """The identification steps a real agent does first, which the reference often leaves out."""
    db = env.tools.db
    for name, arguments in actions:
        if spec(domain).tools[name].effect is Effect.NONE:
            continue
        if domain is Domain.TELECOM:
            return [("get_customer_by_id", {"customer_id": arguments["customer_id"]})]
        owner = arguments.get("user_id") or (
            db.orders[arguments["order_id"]].user_id
            if domain is Domain.RETAIL
            else db.reservations[arguments["reservation_id"]].user_id
        )
        profile = ("get_user_details", {"user_id": owner})
        if domain is Domain.AIRLINE:
            return [profile]
        return [("find_user_id_by_email", {"email": db.users[owner].email}), profile]
    return []


def test_redaction():
    text = 'ann.lee+x@mail.co.uk, 555-123-2002, (555) 123-2002, "dob": "1985-06-15"'
    assert redact(text) == '[email], [phone], [phone], "dob": "[dob]"'
    assert redact("card 4111 1111 1111 1111.") == "card [card]."
    keep = "#W5918442 item 4107812777 on 2024-05-15 order 2024-05-15T15:00:00 $1,234.50"
    assert redact(keep) == keep
