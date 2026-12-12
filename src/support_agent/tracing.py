"""Send LangChain and LangGraph spans to Phoenix over OpenTelemetry."""

import time

import httpx
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from phoenix.otel import HTTPSpanExporter, register

from support_agent.config import Settings, get_settings
from support_agent.guardrails.redaction import RedactingExporter

_provider: TracerProvider | None = None


def setup_tracing(settings: Settings | None = None) -> TracerProvider | None:
    """Start tracing once per process. Returns None when tracing is disabled.

    Call `shutdown_tracing()` before a short-lived process exits, or batched spans are lost.
    """
    global _provider
    settings = settings or get_settings()
    if not settings.tracing_enabled:
        return None
    if _provider is None:
        endpoint = f"{settings.phoenix_collector_endpoint.rstrip('/')}/v1/traces"
        _provider = register(
            project_name=settings.phoenix_project_name,
            endpoint=endpoint,
            protocol="http/protobuf",
            batch=True,
            verbose=False,
        )
        if settings.trace_redaction:
            # Replaces the processor that register() installed.
            exporter = RedactingExporter(HTTPSpanExporter(endpoint=endpoint))
            _provider.add_span_processor(BatchSpanProcessor(exporter))
        LangChainInstrumentor().instrument(tracer_provider=_provider)
    return _provider


def _phoenix_is_up(settings: Settings) -> bool:
    try:
        return httpx.get(f"{settings.phoenix_collector_endpoint}/healthz", timeout=3).is_success
    except httpx.TransportError:
        return False


def start_tracing_if_available(settings: Settings) -> None:
    """Trace when Phoenix is running, and carry on without it otherwise."""
    if not settings.tracing_enabled:
        return
    deadline = time.monotonic() + settings.tracing_wait_seconds
    while not (up := _phoenix_is_up(settings)) and time.monotonic() < deadline:
        time.sleep(1)
    if up:
        setup_tracing(settings)
    else:
        print("Phoenix is not running, so nothing is traced. Start it with: uv run phoenix serve")


def shutdown_tracing() -> None:
    """Flush pending spans and stop tracing."""
    global _provider
    if _provider is not None:
        LangChainInstrumentor().uninstrument()
        _provider.shutdown()
        _provider = None
