from dataclasses import replace

import pytest
from helpers import calls
from langchain_core.messages import AIMessage
from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Action
from tau2.metrics.agent_metrics import pass_hat_k as tau2_pass_hat_k
from test_tau2_agent import reference_script, simulate

from support_agent.config import ApprovalMode
from support_agent.domains import ESCALATION_TOOL, Domain
from support_agent.evals.metrics import (
    Conversation,
    _conversation,
    compute,
    count_matches,
    pass_hat_k,
)
from support_agent.evals.report import render, write_csv

BASE = Conversation(
    domain=Domain.RETAIL,
    task_id="a",
    trial=0,
    passed=True,
    infra_error=False,
    ended="user_stop",
    expected=2,
    expected_found=2,
    writes=1,
    writes_correct=1,
    writes_expected=1,
    transferred=False,
    transfer_expected=False,
    blocks=(),
    signoffs=(),
    model_calls=3,
    cost=0.1,
    duration=1.0,
)
LOST = replace(BASE, passed=False)


def test_pass_hat_k_agrees_with_tau2():
    for trials in range(1, 6):
        for successes in range(trials + 1):
            for k in range(1, trials + 1):
                ours = pass_hat_k(trials, successes, k)
                assert ours == tau2_pass_hat_k(trials, successes, k)


def test_pass_hat_k_is_stricter_than_success_rate():
    metrics = compute([BASE, LOST, replace(BASE, task_id="b"), replace(BASE, task_id="b")])
    assert metrics.success_rate == 0.75
    assert metrics.pass_hat == {1: 0.75, 2: 0.5}


def test_infrastructure_errors_are_left_out_of_rates():
    crashed = replace(LOST, infra_error=True)
    metrics = compute([BASE, crashed])
    assert (metrics.success_rate, metrics.conversations, metrics.infra_errors) == (1.0, 1, 1)
    assert compute([crashed]).success_rate is None


def test_rates_with_nothing_to_measure_are_not_zero():
    metrics = compute([replace(BASE, writes=0, writes_correct=0, writes_expected=0)])
    assert metrics.write_precision is None
    assert metrics.write_recall is None


def test_interval_stays_wide_when_a_few_tasks_all_pass():
    low, high = compute([replace(BASE, task_id=str(n)) for n in range(5)]).success_interval
    assert low == pytest.approx(0.566, abs=0.001)
    assert high == pytest.approx(1.0)


def test_same_task_id_in_two_domains_is_two_tasks():
    assert compute([BASE, replace(LOST, domain=Domain.AIRLINE)]).tasks == 2


def test_each_call_matches_at_most_one_expected_action():
    action = Action(action_id="1", name="f", arguments={"x": 1})
    call = ToolCall(name="f", arguments={"x": 1})
    assert count_matches([action, action], [call]) == 1
    assert count_matches([action], [call, call]) == 1
    assert count_matches([action], [ToolCall(name="f", arguments={"x": 2})]) == 0


def test_escalation_counts_transfers_and_denials_once():
    both = replace(BASE, transferred=True, signoffs=((False, True),))
    denied = replace(BASE, signoffs=((False, False), (True, True)))
    metrics = compute([both, denied, BASE, replace(LOST, transfer_expected=True)])
    assert metrics.escalation_rate == 0.5
    assert metrics.transfer_rate == 0.25
    assert (metrics.unneeded_transfers, metrics.missed_transfers) == (1, 1)
    assert metrics.signoffs["denied, correct action"] == 1


def evaluate(script, mode=ApprovalMode.ALWAYS):
    task, simulation = simulate(script, mode)
    return _conversation(Domain.RETAIL, task, simulation)


@pytest.fixture(scope="module")
def reference():
    task, _ = simulate([AIMessage("hi")])
    return reference_script(task)


def test_reads_a_perfect_simulation(reference):
    c = evaluate([*reference, AIMessage("Done")])
    assert c.passed
    assert c.expected_found == c.expected == len(reference)
    assert (c.writes, c.writes_correct, c.writes_expected) == (1, 1, 1)
    assert c.signoffs == ((True, True),)


def test_reads_a_denied_simulation(reference):
    c = evaluate([*reference, AIMessage("Sorry")], ApprovalMode.DENY)
    assert not c.passed
    assert (c.writes, c.writes_expected) == (0, 1)
    assert c.signoffs == ((False, True),)


def test_reads_blocks_and_transfers(reference):
    c = evaluate([calls("nope"), calls(ESCALATION_TOOL, summary="x")])
    assert c.blocks == ("unknown_tool",)
    assert c.transferred and not c.transfer_expected


def test_report_and_csv(tmp_path):
    airline = replace(LOST, domain=Domain.AIRLINE, blocks=("repeated_call",))
    report = render([BASE, airline], baseline=[LOST])
    assert "| Task success | 100% | 0% | 50% |" in report
    assert "repeated_call" in report
    assert "On the 1 tasks both runs attempted" in report
    assert "| Task success | 0% | 100% |" in report
    write_csv([BASE, airline], tmp_path / "c.csv")
    assert len((tmp_path / "c.csv").read_text().splitlines()) == 3
