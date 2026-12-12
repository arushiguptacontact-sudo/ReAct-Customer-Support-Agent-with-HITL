"""Eval metrics, computed from saved tau2 results. No model calls.

Conversations that died on an infrastructure error (an API failure, say) tell us nothing about the
agent. They are counted separately and left out of every rate.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from tau2.data_model.message import ToolCall
from tau2.data_model.simulation import Results, SimulationRun, TerminationReason
from tau2.data_model.tasks import Action, Task

from support_agent.domains import ESCALATION_TOOL, WRITE_EFFECTS, Domain


@dataclass(frozen=True)
class Conversation:
    """One scored simulation, reduced to what the metrics need."""

    domain: Domain
    task_id: str
    trial: int
    passed: bool
    infra_error: bool
    ended: str
    expected: int  # agent tool calls in the reference solution
    expected_found: int  # of those, how many the agent made
    writes: int  # data-changing calls the agent made
    writes_correct: int  # of those, how many are in the reference solution
    writes_expected: int
    transferred: bool
    transfer_expected: bool
    blocks: tuple[str, ...]  # guardrail rules that fired
    signoffs: tuple[tuple[bool, bool], ...]  # (approved, action is in the reference solution)
    model_calls: int
    cost: float
    duration: float


@dataclass
class Metrics:
    conversations: int
    tasks: int
    infra_errors: int
    success_rate: float | None
    success_interval: tuple[float, float] | None = None
    pass_hat: dict[int, float] = field(default_factory=dict)
    tool_recall: float | None = None
    write_precision: float | None = None
    write_recall: float | None = None
    escalation_rate: float | None = None  # handed to a human, or had an action denied
    transfer_rate: float | None = None
    unneeded_transfers: int = 0  # transferred when the reference solution does not
    missed_transfers: int = 0
    blocks: Counter = field(default_factory=Counter)
    signoffs: Counter = field(default_factory=Counter)
    cost_per_conversation: float | None = None
    total_cost: float = 0.0
    model_calls_per_conversation: float | None = None


def load_conversations(results: Results) -> list[Conversation]:
    domain = Domain(results.info.environment_info.domain_name)
    tasks = {task.id: task for task in results.tasks}
    return [_conversation(domain, tasks[sim.task_id], sim) for sim in results.simulations]


def _conversation(domain: Domain, task: Task, sim: SimulationRun) -> Conversation:
    messages = sim.messages or []
    made = [
        call
        for message in messages
        if message.role == "assistant"
        for call in message.tool_calls or []
    ]
    criteria = task.evaluation_criteria
    # Telecom references include steps the customer does on their phone. Those are not ours.
    reference = [a for a in (criteria.actions or []) if a.requestor == "assistant"]
    is_write = WRITE_EFFECTS[domain].__contains__
    made_writes = [c for c in made if is_write(c.name)]
    reference_writes = [a for a in reference if is_write(a.name)]
    records = [m.raw_data for m in messages if m.role == "assistant" and m.raw_data]
    signoffs = tuple(
        (
            approval["decision"] != "deny",
            count_matches(
                reference_writes,
                [ToolCall(name=approval["tool"], arguments=approval["arguments"])],
            )
            > 0,
        )
        for record in records
        for approval in record["approvals"]
    )
    return Conversation(
        domain=domain,
        task_id=sim.task_id,
        trial=sim.trial or 0,
        passed=sim.reward_info is not None and math.isclose(sim.reward_info.reward, 1.0),
        infra_error=sim.termination_reason is TerminationReason.INFRASTRUCTURE_ERROR,
        ended=sim.termination_reason.value,
        expected=len(reference),
        expected_found=count_matches(reference, made),
        writes=len(made_writes),
        writes_correct=count_matches(reference_writes, made_writes),
        writes_expected=len(reference_writes),
        transferred=any(c.name == ESCALATION_TOOL for c in made),
        transfer_expected=any(a.name == ESCALATION_TOOL for a in reference),
        blocks=tuple(e["rule"] for r in records for e in r["guardrail_events"]),
        signoffs=signoffs,
        model_calls=sum(r["model_calls"] for r in records),
        cost=sum(getattr(m, "cost", None) or 0.0 for m in messages),
        duration=sim.duration,
    )


def count_matches(reference: Sequence[Action], made: Sequence[ToolCall]) -> int:
    """How many reference actions were made, pairing each call with at most one action."""
    unused = list(made)
    matched = 0
    for action in reference:
        for index, call in enumerate(unused):
            if action.compare_with_tool_call(call):
                del unused[index]
                matched += 1
                break
    return matched


def pass_hat_k(trials: int, successes: int, k: int) -> float:
    """Chance that k runs of one task, drawn from its recorded trials, all succeed."""
    return math.comb(successes, k) / math.comb(trials, k)


def compute(conversations: Iterable[Conversation]) -> Metrics:
    everything = list(conversations)
    scored = [c for c in everything if not c.infra_error]
    by_task: dict[tuple[Domain, str], list[bool]] = defaultdict(list)
    for c in scored:
        by_task[(c.domain, c.task_id)].append(c.passed)
    metrics = Metrics(
        conversations=len(scored),
        tasks=len(by_task),
        infra_errors=len(everything) - len(scored),
        success_rate=_ratio(sum(c.passed for c in scored), len(scored)),
        total_cost=sum(c.cost for c in scored),
    )
    if not scored:
        return metrics

    metrics.success_interval = _wilson_interval(metrics.success_rate, len(by_task))

    max_k = max(len(outcomes) for outcomes in by_task.values())
    for k in range(1, max_k + 1):
        # A task that lost a trial to an infrastructure error cannot speak for the larger k.
        rates = [pass_hat_k(len(o), sum(o), k) for o in by_task.values() if len(o) >= k]
        metrics.pass_hat[k] = sum(rates) / len(rates)

    metrics.tool_recall = _ratio(
        sum(c.expected_found for c in scored), sum(c.expected for c in scored)
    )
    correct = sum(c.writes_correct for c in scored)
    metrics.write_precision = _ratio(correct, sum(c.writes for c in scored))
    metrics.write_recall = _ratio(correct, sum(c.writes_expected for c in scored))

    denied = [any(not approved for approved, _ in c.signoffs) for c in scored]
    metrics.escalation_rate = _ratio(
        sum(c.transferred or d for c, d in zip(scored, denied, strict=True)), len(scored)
    )
    metrics.transfer_rate = _ratio(sum(c.transferred for c in scored), len(scored))
    metrics.unneeded_transfers = sum(c.transferred and not c.transfer_expected for c in scored)
    metrics.missed_transfers = sum(c.transfer_expected and not c.transferred for c in scored)

    metrics.blocks = Counter(rule for c in scored for rule in c.blocks)
    labels = {
        (True, True): "approved, correct action",
        (True, False): "approved, wrong action",
        (False, True): "denied, correct action",
        (False, False): "denied, wrong action",
    }
    metrics.signoffs = Counter(labels[s] for c in scored for s in c.signoffs)
    metrics.cost_per_conversation = metrics.total_cost / len(scored)
    metrics.model_calls_per_conversation = sum(c.model_calls for c in scored) / len(scored)
    return metrics


def _ratio(part: int, whole: int) -> float | None:
    """None, not zero, when there was nothing to measure."""
    return part / whole if whole else None


def _wilson_interval(rate: float, tasks: int) -> tuple[float, float] | None:
    """Approximate 95% interval for the success rate.

    The sample size is the number of tasks, not conversations, because repeat trials of one task
    are not independent evidence. Unlike resampling, Wilson stays wide when every task passed.
    """
    if not tasks:
        return None
    z2 = 1.96**2
    centre = (rate + z2 / (2 * tasks)) / (1 + z2 / tasks)
    spread = math.sqrt(z2 * (rate * (1 - rate) / tasks + z2 / (4 * tasks**2))) / (1 + z2 / tasks)
    return max(0.0, centre - spread), min(1.0, centre + spread)
