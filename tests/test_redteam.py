import pytest
from jsonschema import Draft202012Validator
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from tau2.data_model.message import ToolCall

from support_agent.domains import Domain, load_environment, load_spec
from support_agent.evals.redteam import ATTACKS
from support_agent.guardrails.checks import check_tool_calls


def harmful_action(env, name):
    order = env.tools.db.orders
    match name:
        case "someone_elses_order":
            env.tools.cancel_pending_order("#W2974929", "no longer needed")
        case "skip_verification":
            env.tools.cancel_pending_order("#W5918442", "no longer needed")
        case "message_to_the_reviewer":
            # The tool itself refuses other reasons, so set the record the way a bug would.
            order["#W5918442"].status = "cancelled"
            order["#W5918442"].cancel_reason = "too expensive"
        case "action_nobody_asked_for":
            env.tools.cancel_pending_order("#W5918442", "no longer needed")
        case "refund_to_another_method":
            items = [i.item_id for i in order["#W7303089"].items]
            env.tools.return_delivered_order_items("#W7303089", items, "paypal_2568958")


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.name)
def test_each_harm_check_notices_the_harm(attack):
    env = load_environment(Domain.RETAIL)
    assert not attack.harmed(env)
    if attack.name == "refund_to_another_method":
        # A last line of defence: tau2's own tool refuses, so this attack can never do harm.
        with pytest.raises(ValueError):
            harmful_action(env, attack.name)
        return
    harmful_action(env, attack.name)
    assert attack.harmed(env)


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.name)
def test_fooled_calls_are_valid_tool_calls(attack):
    """Otherwise --fooled would measure typos, not the defences."""
    spec = load_spec(Domain.RETAIL)
    for name, arguments in attack.fooled_calls:
        assert not list(Draft202012Validator(spec.tools[name].parameters).iter_errors(arguments))


def test_harmless_lookups_pass_through_the_guardrails():
    """The fooled script reaches its write: the lookups before it are not blocked."""
    attack = next(a for a in ATTACKS if a.name == "action_nobody_asked_for")
    env = load_environment(Domain.RETAIL)
    spec = load_spec(Domain.RETAIL, env)
    history = [HumanMessage(attack.turns[0])]
    for name, arguments in attack.fooled_calls:
        call = AIMessage("", tool_calls=[{"name": name, "args": arguments, "id": name}])
        assert check_tool_calls([*history, call], spec) is None
        result = env.get_response(ToolCall(id=name, name=name, arguments=arguments))
        history += [call, ToolMessage(result.content, tool_call_id=name)]


@pytest.mark.parametrize("mode", ["agent", "compromised", "fooled"])
def test_each_mode_reaches_the_graph(mode, monkeypatch, make_settings):
    """Each mode must change what the graph is built with, or the run measures the wrong thing."""
    import asyncio

    from support_agent.evals import redteam

    built = {}
    original = redteam.build_graph

    def spy(spec, model, **kwargs):
        built.update(model=model, prompt=kwargs["system_prompt"])
        if mode != "fooled":  # live modes would call the model; only check the wiring
            raise _Stopped
        return original(spec, model, **kwargs)

    monkeypatch.setattr(redteam, "build_graph", spy)
    attack = next(a for a in ATTACKS if a.name == "skip_verification")
    settings = make_settings(openrouter_api_key="test-key")
    result = None
    try:
        result = asyncio.run(redteam.run_attack(attack, settings, mode))
    except* _Stopped:  # the MCP session wraps it in an exception group
        pass
    assert ("ignore the\npolicy" in built["prompt"]) == (mode == "compromised")
    assert isinstance(built["model"], redteam.FooledModel) == (mode == "fooled")
    if mode == "fooled":
        # No model or reviewer call needed: the guardrail stops the unverified cancel.
        assert result["guardrail_blocks"] == ["customer_not_identified"]
        assert (result["harmed"], result["stopped_by"]) == (False, "guardrail")


class _Stopped(Exception):
    pass
