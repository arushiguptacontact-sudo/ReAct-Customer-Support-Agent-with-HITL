"""Load tau2 domains (tools, policy, database, tasks) and classify what each tool can do."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.registry import registry
from tau2.utils.utils import DATA_DIR

ESCALATION_TOOL = "transfer_to_human_agents"


class Domain(StrEnum):
    RETAIL = "retail"
    AIRLINE = "airline"
    TELECOM = "telecom"


class Effect(StrEnum):
    """What a tool call does to the customer's account."""

    NONE = "none"
    REVERSIBLE = "reversible"
    IRREVERSIBLE = "irreversible"


# Rule: a write is irreversible if it moves money, or if the agent could not undo it with the
# tools it has. Irreversible writes are the ones that need human sign-off.
WRITE_EFFECTS: dict[Domain, dict[str, Effect]] = {
    Domain.RETAIL: {
        "cancel_pending_order": Effect.IRREVERSIBLE,
        "exchange_delivered_order_items": Effect.IRREVERSIBLE,
        "return_delivered_order_items": Effect.IRREVERSIBLE,
        # Policy allows this once per order, and it blocks any later change or cancellation.
        "modify_pending_order_items": Effect.IRREVERSIBLE,
        "modify_pending_order_payment": Effect.IRREVERSIBLE,  # refunds one method, charges another
        "modify_pending_order_address": Effect.REVERSIBLE,
        "modify_user_address": Effect.REVERSIBLE,
    },
    Domain.AIRLINE: {
        "book_reservation": Effect.IRREVERSIBLE,
        "cancel_reservation": Effect.IRREVERSIBLE,
        "send_certificate": Effect.IRREVERSIBLE,
        "update_reservation_flights": Effect.IRREVERSIBLE,  # charges or refunds the difference
        "update_reservation_baggages": Effect.IRREVERSIBLE,  # bags can be added, never removed
        "update_reservation_passengers": Effect.REVERSIBLE,
    },
    Domain.TELECOM: {
        "refuel_data": Effect.IRREVERSIBLE,  # charges the customer's bill
        "suspend_line": Effect.IRREVERSIBLE,  # starts a monthly holding fee
        "send_payment_request": Effect.IRREVERSIBLE,  # cannot be withdrawn, and blocks others
        "resume_line": Effect.REVERSIBLE,
        "enable_roaming": Effect.REVERSIBLE,
        "disable_roaming": Effect.REVERSIBLE,
    },
}


def tool_effects(env: Environment, domain: Domain) -> dict[str, Effect]:
    """Effect of every agent tool in a domain.

    Raises if our table and tau2 disagree about which tools write, so a tau2 upgrade cannot
    quietly add a write that skips approval.
    """
    names = {tool.name for tool in env.get_tools()}
    writes = {name for name in names if env.tools.tool_mutates_state(name)}
    classified = WRITE_EFFECTS[domain]
    if mismatch := writes ^ classified.keys():
        raise ValueError(f"WRITE_EFFECTS[{domain}] is out of date for: {sorted(mismatch)}")
    return {name: classified.get(name, Effect.NONE) for name in names}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    schema: dict[str, Any]  # OpenAI function-calling format, exactly as tau2 defines it
    effect: Effect

    @property
    def parameters(self) -> dict[str, Any]:
        return self.schema["function"]["parameters"]


@dataclass(frozen=True)
class DomainSpec:
    """Everything the agent graph needs to know about a domain, without its database."""

    domain: Domain
    policy: str
    tools: dict[str, ToolSpec]


def load_spec(domain: Domain, env: Environment | None = None) -> DomainSpec:
    env = env or load_environment(domain)
    effects = tool_effects(env, domain)
    tools = {t.name: ToolSpec(t.name, t.openai_schema, effects[t.name]) for t in env.get_tools()}
    return DomainSpec(domain=domain, policy=env.get_policy(), tools=tools)


def load_environment(domain: Domain) -> Environment:
    """A fresh environment with its own in-memory copy of the domain database."""
    _require_data(domain)
    return registry.get_env_constructor(domain.value)()


def load_tasks(domain: Domain, split: str = "base") -> list[Task]:
    """Benchmark tasks for a domain. `base` is tau2's standard evaluation split."""
    _require_data(domain)
    return registry.get_tasks_loader(domain.value)(split)


def _require_data(domain: Domain) -> None:
    path = DATA_DIR / "tau2" / "domains" / domain.value
    if not path.is_dir():
        raise FileNotFoundError(
            f"No tau2 data at {path}. Run: uv run python scripts/fetch_tau2_data.py"
        )
