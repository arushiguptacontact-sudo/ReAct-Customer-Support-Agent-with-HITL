"""Settings, read from environment variables and .env."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ApprovalMode(StrEnum):
    """Who signs off irreversible actions."""

    HUMAN = "human"  # pause until a person answers
    POLICY_JUDGE = "policy_judge"  # a second model checks the action against the policy
    ALWAYS = "always"  # approve everything: the no-sign-off baseline for evals
    DENY = "deny"  # refuse everything


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    # Optional so that tests and tooling that never call a model can run without a key.
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    agent_model: str = "anthropic/claude-sonnet-5.5"
    user_sim_model: str = "anthropic/claude-haiku-5.5"

    judge_model: str = "anthropic/claude-sonnet-5.5"
    approval_mode: ApprovalMode = ApprovalMode.HUMAN

    # Live API. Approval endpoints stay off until a reviewer key is set.
    reviewer_api_key: SecretStr | None = None
    # Customer logins, as `name:hash` entries from scripts/add_customer.py. Unset, the chat is open
    # to anyone who can reach it, which is only right on your own machine.
    customer_accounts: SecretStr | None = None
    # Signs session cookies. Unset, a random one is made at startup: a restart signs everyone out.
    session_secret: SecretStr | None = None
    session_hours: int = 12
    api_domains: str = "retail,airline,telecom"
    api_db_path: Path = PROJECT_ROOT / "var" / "threads.sqlite"

    temporal_address: str = "localhost:7233"

    tau2_data_dir: Path = PROJECT_ROOT / "data"

    tracing_enabled: bool = True
    tracing_wait_seconds: int = 0  # how long to wait for Phoenix when starting together
    trace_redaction: bool = True
    phoenix_collector_endpoint: str = "http://localhost:6006"
    phoenix_project_name: str = "support-agent"

    @property
    def domain_names(self) -> list[str]:
        return [name.strip() for name in self.api_domains.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()
