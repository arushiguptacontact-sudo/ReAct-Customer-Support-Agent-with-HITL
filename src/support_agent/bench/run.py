"""Run the agent on tau2-bench tasks. This makes paid model calls.

    uv run python -m support_agent.bench.run --domain retail --num-tasks 3 --trials 2

Writes results/<run name>/results.json in tau2's own format.
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

import httpx
import litellm
from loguru import logger
from tau2.data_model.semantic_communication import CommunicateScoring, SemanticCommunicateSettings
from tau2.data_model.simulation import Results, TerminationReason, TextRunConfig
from tau2.data_model.tasks import Task
from tau2.evaluator import evaluator_nl_assertions
from tau2.registry import registry
from tau2.runner.batch import run_tasks

from support_agent.bench.tau2_agent import make_factory
from support_agent.config import PROJECT_ROOT, ApprovalMode, Settings, get_settings
from support_agent.domains import Domain, load_spec, load_tasks
from support_agent.graph.approval import make_approver
from support_agent.llm import MAX_TOKENS, MissingAPIKeyError, get_llm
from support_agent.tracing import shutdown_tracing, start_tracing_if_available

RESULTS_DIR = PROJECT_ROOT / "results"

# tau2's default graders, reached through OpenRouter instead of OpenAI directly.
NL_GRADER = "openrouter/openai/gpt-5.4-mini"
COMMUNICATE_GRADER = "openrouter/openai/gpt-5.5"
GRADER_ARGS = {"reasoning_effort": "low", "max_tokens": MAX_TOKENS}


def run_benchmark(
    domain: Domain,
    *,
    approval_mode: ApprovalMode,
    task_ids: list[str] | None = None,
    num_tasks: int | None = None,
    trials: int = 1,
    concurrency: int = 3,
    settings: Settings | None = None,
) -> tuple[Results, Path]:
    settings = settings or get_settings()
    if settings.openrouter_api_key is None:
        raise MissingAPIKeyError("Set OPENROUTER_API_KEY in .env before running the benchmark")
    if approval_mode is ApprovalMode.HUMAN:
        raise ValueError("The benchmark runs unattended, so it cannot wait for human approval")

    tasks = load_tasks(domain)
    if task_ids:
        if unknown := set(task_ids) - {t.id for t in tasks}:
            raise ValueError(f"No such {domain} tasks: {sorted(unknown)}")
        tasks = [t for t in tasks if t.id in task_ids]
    if num_tasks:
        tasks = spread(tasks, num_tasks)

    user_model = f"openrouter/{settings.user_sim_model}"
    _route_tau2_through_openrouter(settings, [user_model, NL_GRADER, COMMUNICATE_GRADER])

    spec = load_spec(domain)
    judge = None
    if approval_mode is ApprovalMode.POLICY_JUDGE:
        judge = get_llm(settings.judge_model, settings)
    factory = make_factory(
        spec,
        lambda model: get_llm(model, settings),
        make_approver(approval_mode, spec, judge),
    )
    name = f"{domain}-{approval_mode}-{datetime.now():%Y%m%d-%H%M%S}"
    registry.register_agent_factory(factory, name)

    config = TextRunConfig(
        domain=domain.value,
        agent=name,
        llm_agent=settings.agent_model,
        llm_args_agent={},
        llm_user=user_model,
        llm_args_user={"max_tokens": MAX_TOKENS},
        num_trials=trials,
        max_concurrency=concurrency,
        max_retries=1,  # a retry pays for the whole conversation again
        hallucination_retries=0,  # off: it needs a direct Anthropic key
        communicate_scoring=CommunicateScoring(
            judge=SemanticCommunicateSettings(model=COMMUNICATE_GRADER, model_args=GRADER_ARGS)
        ),
    )
    save_dir = RESULTS_DIR / name
    logger.enable("tau2")  # run_tasks limits it to errors, which must be visible here
    try:
        results = run_tasks(
            config,
            tasks,
            save_path=save_dir / "results.json",
            save_dir=save_dir,
            console_display=False,
        )
    finally:
        logger.disable("tau2")
    return results, save_dir


def spread(tasks: list[Task], count: int) -> list[Task]:
    """`count` evenly spaced tasks. tau2 groups similar tasks, so the first N are not typical."""
    count = min(count, len(tasks))
    return [tasks[(2 * i + 1) * len(tasks) // (2 * count)] for i in range(count)]


def _route_tau2_through_openrouter(settings: Settings, models: list[str]) -> None:
    """Point tau2's own model calls (simulated customer and graders) at OpenRouter."""
    os.environ["OPENROUTER_API_KEY"] = settings.openrouter_api_key.get_secret_value()
    # tau2 has no setting for this grader, so replace the name it looks up.
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = NL_GRADER
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = GRADER_ARGS

    # LiteLLM's built-in price list is older than these models. Without prices tau2 records $0.
    response = httpx.get(f"{settings.openrouter_base_url}/models", timeout=30)
    response.raise_for_status()
    prices = {m["id"]: m["pricing"] for m in response.json()["data"]}
    for model in models:
        slug = model.removeprefix("openrouter/")
        if slug not in prices:
            raise ValueError(f"OpenRouter has no model named {slug}")
        entry = {
            "input_cost_per_token": float(prices[slug]["prompt"]),
            "output_cost_per_token": float(prices[slug]["completion"]),
            "litellm_provider": "openrouter",
            "mode": "chat",
        }
        litellm.register_model({model: entry})


def summarize(results: Results) -> str:
    lines = []
    for sim in results.simulations:
        if sim.termination_reason is TerminationReason.INFRASTRUCTURE_ERROR:
            error = str((sim.info or {}).get("error", "unknown"))[:200]
            lines.append(f"task {sim.task_id} trial {sim.trial}: NOT SCORED ({error})")
            continue
        reward = sim.reward_info.reward if sim.reward_info else 0.0
        replies = [m.raw_data for m in sim.messages or [] if m.role == "assistant" and m.raw_data]
        blocks = [e["rule"] for r in replies for e in r["guardrail_events"]]
        approvals = [a["decision"] for r in replies for a in r["approvals"]]
        # Not sim.agent_cost: tau2 leaves that empty because its fixed greeting has no cost.
        cost = sum(getattr(m, "cost", None) or 0 for m in sim.messages or [])
        lines.append(
            f"task {sim.task_id} trial {sim.trial}: {'PASS' if reward == 1 else 'FAIL'} "
            f"({sim.termination_reason.value}, {sum(r['model_calls'] for r in replies)} model "
            f"calls, {sim.duration:.0f}s, ${cost:.3f}) blocks={blocks} approvals={approvals}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agent on tau2-bench (paid model calls)")
    parser.add_argument("--domain", type=Domain, choices=list(Domain), required=True)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--task-ids", nargs="+")
    which.add_argument("--num-tasks", type=int, help="run N tasks, evenly spread")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument(
        "--approval",
        type=ApprovalMode,
        choices=[m for m in ApprovalMode if m is not ApprovalMode.HUMAN],
        default=ApprovalMode.POLICY_JUDGE,
    )
    args = parser.parse_args()

    settings = get_settings()
    start_tracing_if_available(settings)
    try:
        results, save_dir = run_benchmark(
            args.domain,
            approval_mode=args.approval,
            task_ids=args.task_ids,
            num_tasks=args.num_tasks,
            trials=args.trials,
            concurrency=args.concurrency,
            settings=settings,
        )
    finally:
        shutdown_tracing()
    print(summarize(results))
    print(f"Saved to {save_dir}")


if __name__ == "__main__":
    main()
