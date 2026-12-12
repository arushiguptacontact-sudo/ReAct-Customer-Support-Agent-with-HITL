"""Full tau2 simulations with a scripted agent and customer: no model calls, real scoring."""

from types import SimpleNamespace

import pytest
from helpers import ScriptedModel, calls
from langchain_core.messages import AIMessage
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolMessage, UserMessage
from tau2.data_model.simulation import TextRunConfig
from tau2.evaluator.evaluator import EvaluationType
from tau2.multilingual.runtime import load_run_language
from tau2.orchestrator.orchestrator import Orchestrator
from tau2.runner.simulation import run_simulation
from tau2.user.user_simulator import UserSimulator

from support_agent.bench.run import run_benchmark, summarize
from support_agent.bench.tau2_agent import make_factory, to_langchain, to_tau2
from support_agent.config import ApprovalMode
from support_agent.domains import Domain, load_environment, load_spec, load_tasks
from support_agent.graph.approval import make_approver


class ScriptedCustomer(UserSimulator):
    def __init__(self, script):
        super().__init__(llm="none", instructions="")
        self.script = list(script)

    def generate_next_message(self, message, state):
        return UserMessage(role="user", content=self.script.pop(0), cost=0.0), state


def simulate(script, mode=ApprovalMode.ALWAYS, task_id="0", said=("hi", "###STOP###")):
    env = load_environment(Domain.RETAIL)
    spec = load_spec(Domain.RETAIL, env)
    task = next(t for t in load_tasks(Domain.RETAIL) if t.id == task_id)
    model = ScriptedModel(script=script)
    factory = make_factory(spec, lambda _: model, make_approver(mode, spec))
    agent = factory(env.get_tools(), env.get_policy(), llm="x", task=task)
    orchestrator = Orchestrator("retail", agent, ScriptedCustomer(said), env, task)
    return task, run_simulation(orchestrator, evaluation_type=EvaluationType.ENV)


def reference_script(task):
    return [calls(a.name, **a.arguments) for a in task.evaluation_criteria.actions]


def replies(simulation):
    return [m.raw_data for m in simulation.messages if m.role == "assistant" and m.raw_data]


@pytest.fixture(scope="module")
def task():
    return next(t for t in load_tasks(Domain.RETAIL) if t.id == "0")


def test_reference_solution_scores_full_marks(task):
    script = [*reference_script(task), AIMessage("Done")]
    _, simulation = simulate(script)
    assert simulation.reward_info.reward == 1.0
    assert [a["decision"] for r in replies(simulation) for a in r["approvals"]] == ["approve"]


def test_denied_action_never_reaches_tau2(task):
    script = [*reference_script(task), AIMessage("Sorry")]
    _, simulation = simulate(script, ApprovalMode.DENY)
    assert simulation.reward_info.reward == 0.0
    write = script[-2].tool_calls[0]["name"]
    sent = [c.name for m in simulation.messages for c in getattr(m, "tool_calls", None) or []]
    assert write not in sent


def test_blocked_attempts_are_recorded_but_hidden_from_tau2(task):
    script = [calls("no_such_tool"), *reference_script(task), AIMessage("Done")]
    _, simulation = simulate(script)
    assert simulation.reward_info.reward == 1.0
    first = replies(simulation)[0]
    assert [e["rule"] for e in first["guardrail_events"]] == ["unknown_tool"]
    assert first["model_calls"] == 2


def test_summary_counts_agent_cost_despite_the_free_greeting(task):
    reply = AIMessage("Done", response_metadata={"token_usage": {"cost": 0.25}})
    _, simulation = simulate([*reference_script(task), reply])
    summary = summarize(SimpleNamespace(simulations=[simulation]))
    assert "PASS" in summary and "$0.250" in summary


def test_message_conversion_round_trips():
    original = to_tau2(calls("calculate", "c1", expression="1"))
    assert to_tau2(to_langchain(original)[0]) == original
    text = AssistantMessage(role="assistant", content="hello")
    assert to_tau2(to_langchain(text)[0]) == text
    failed = ToolMessage(id="c1", role="tool", content="Error: x", error=True)
    [converted] = to_langchain(MultiToolMessage(role="tool", tool_messages=[failed]))
    assert (converted.status, converted.tool_call_id) == ("error", "c1")


@pytest.mark.parametrize("domain", list(Domain))
def test_downloaded_data_is_enough_for_the_batch_runner(domain):
    load_run_language(TextRunConfig(domain=domain.value))


def test_benchmark_refuses_human_mode(make_settings):
    with pytest.raises(ValueError, match="unattended"):
        run_benchmark(
            Domain.RETAIL,
            approval_mode=ApprovalMode.HUMAN,
            settings=make_settings(openrouter_api_key="k"),
        )
