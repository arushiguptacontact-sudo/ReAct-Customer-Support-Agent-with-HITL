"""Chat models served through OpenRouter's OpenAI-compatible API."""

from typing import Any

from langchain_openai import ChatOpenAI

from support_agent.config import Settings, get_settings

# OpenRouter holds credit for the longest reply a request allows, so leaving this unset can fail
# with a 402 even when there is enough credit for the real reply.
MAX_TOKENS = 4096


class MissingAPIKeyError(RuntimeError):
    pass


def get_llm(
    model: str | None = None, settings: Settings | None = None, **kwargs: Any
) -> ChatOpenAI:
    """Build a chat model. `model` is an OpenRouter slug and defaults to AGENT_MODEL.

    Extra keyword arguments go to ChatOpenAI. Temperature is left unset on purpose: some
    models reject it.
    """
    settings = settings or get_settings()
    if settings.openrouter_api_key is None:
        raise MissingAPIKeyError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    model = model or settings.agent_model
    options: dict[str, Any] = {"timeout": 120, "max_retries": 3, "max_tokens": MAX_TOKENS, **kwargs}
    if model.startswith("anthropic/"):
        # Claude caches only on request. The policy and tools repeat on every call, so this
        # makes a multi-step conversation much cheaper.
        options.setdefault("extra_body", {"cache_control": {"type": "ephemeral"}})
    return ChatOpenAI(
        model=model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        # OpenRouter implements Chat Completions; never let the client pick the Responses API.
        use_responses_api=False,
        **options,
    )
