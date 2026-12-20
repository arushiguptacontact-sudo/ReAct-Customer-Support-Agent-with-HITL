"""HTTP API for live conversations, and the two pages that use it.

    uv run uvicorn support_agent.api.app:app

Customers use / (the chat page), /chat and /threads/{id}. When CUSTOMER_ACCOUNTS is set they sign
in first with /login, which sets a session cookie, and each sees only their own conversations.
Reviewers use /review (the review desk), /approvals and /threads/{id}/approve with the
X-Reviewer-Key header, so a customer cannot approve their own request.
"""

import logging
import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import openai
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, model_validator

from support_agent.api.auth import Accounts, Sessions, Throttle, parse_accounts
from support_agent.api.service import (
    ConflictError,
    ConversationService,
    PendingApproval,
    Thread,
    ThreadNotFoundError,
    UnusableDecisionError,
    open_service,
)
from support_agent.config import Settings, get_settings
from support_agent.domains import Domain
from support_agent.graph.approval import ApprovalDecision
from support_agent.llm import get_llm
from support_agent.tracing import shutdown_tracing, start_tracing_if_available

STATIC = Path(__file__).parent / "static"
COOKIE = "session"
log = logging.getLogger(__name__)

# The pages load nothing from elsewhere and run no inline script, so even text that slipped into
# the page as HTML could not run code or send data out. /docs is left alone: it loads from a CDN.
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    # Check for a newer copy on every load, so an update never runs against a stale script or style.
    "Cache-Control": "no-cache",
}


class ChatRequest(BaseModel):
    """Send `domain` to start a conversation, or `thread_id` to continue one."""

    message: str = Field(min_length=1, max_length=4000)
    domain: Domain | None = None
    thread_id: str | None = None

    @model_validator(mode="after")
    def _one_target(self) -> "ChatRequest":
        if (self.domain is None) == (self.thread_id is None):
            raise ValueError("send either `domain` or `thread_id`")
        return self


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)


class SessionInfo(BaseModel):
    login_required: bool
    username: str | None


class ReviewRequest(ApprovalDecision):
    request_id: str = Field(description="`request.id` from GET /approvals")
    # Everyone shares one key, so this name is for the record and is not proof of identity.
    reviewer: str = Field(min_length=1, max_length=100)


def create_app(
    settings: Settings | None = None, make_model: Callable[[str], BaseChatModel] | None = None
) -> FastAPI:
    settings = settings or get_settings()
    make_model = make_model or (lambda model: get_llm(model, settings))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        start_tracing_if_available(settings)
        try:
            async with open_service(settings, make_model) as service:
                app.state.service = service
                yield
        finally:
            shutdown_tracing()

    app = FastAPI(title="Support agent", lifespan=lifespan)

    accounts = None
    if settings.customer_accounts is not None:
        accounts = Accounts(parse_accounts(settings.customer_accounts.get_secret_value()))
    else:
        log.warning("CUSTOMER_ACCOUNTS is not set, so anyone who can reach /chat can use it.")
    secret = settings.session_secret
    sessions = Sessions(
        secret.get_secret_value().encode() if secret else secrets.token_bytes(32),
        settings.session_hours,
    )
    throttle = Throttle()

    def service(request: Request) -> ConversationService:
        return request.app.state.service

    def reviewer(x_reviewer_key: Annotated[str | None, Header()] = None) -> None:
        if settings.reviewer_api_key is None:
            raise HTTPException(503, "Reviews are off. Set REVIEWER_API_KEY to turn them on.")
        expected = settings.reviewer_api_key.get_secret_value().encode()
        if not secrets.compare_digest((x_reviewer_key or "").encode(), expected):
            raise HTTPException(401, "Missing or wrong X-Reviewer-Key")

    def signed_in(request: Request) -> str | None:
        name = sessions.read(request.cookies.get(COOKIE))
        return name if accounts is not None and name in accounts else None

    def customer(request: Request) -> str | None:
        """The signed-in customer, or None when logins are off."""
        if accounts is None:
            return None
        name = signed_in(request)
        if name is None:
            raise HTTPException(401, "Sign in to chat.")
        return name

    Service = Annotated[ConversationService, Depends(service)]
    Customer = Annotated[str | None, Depends(customer)]

    @app.post("/chat")
    async def chat(body: ChatRequest, conversations: Service, owner: Customer) -> Thread:
        if body.thread_id:
            await conversations.check_owner(body.thread_id, owner)
            return await conversations.send(body.thread_id, body.message)
        return await conversations.start(body.domain, body.message, owner)

    @app.get("/threads/{thread_id}")
    async def get_thread(thread_id: str, conversations: Service, owner: Customer) -> Thread:
        await conversations.check_owner(thread_id, owner)
        return await conversations.get(thread_id)

    @app.get("/session")
    async def session(request: Request) -> SessionInfo:
        return SessionInfo(login_required=accounts is not None, username=signed_in(request))

    @app.post("/login")
    async def login(body: LoginRequest, request: Request, response: Response) -> SessionInfo:
        if accounts is None:
            raise HTTPException(404, "Logins are off. Set CUSTOMER_ACCOUNTS to turn them on.")
        name = body.username.strip().lower()
        if wait := throttle.retry_after(name):
            raise HTTPException(
                429, "Too many wrong passwords. Try again later.", {"Retry-After": str(wait)}
            )
        if not accounts.check(name, body.password):
            throttle.failed(name)
            raise HTTPException(401, "Wrong username or password.")
        throttle.succeeded(name)
        https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        response.set_cookie(
            COOKIE,
            sessions.issue(name),
            max_age=sessions.max_age,
            httponly=True,
            secure=https,
            samesite="strict",
        )
        return SessionInfo(login_required=True, username=name)

    @app.post("/logout", status_code=204)
    async def logout(response: Response) -> None:
        response.delete_cookie(COOKIE, httponly=True, samesite="strict")

    @app.get("/approvals", dependencies=[Depends(reviewer)])
    async def approvals(conversations: Service) -> list[PendingApproval]:
        return await conversations.pending()

    @app.post("/threads/{thread_id}/approve", dependencies=[Depends(reviewer)])
    async def approve(thread_id: str, body: ReviewRequest, conversations: Service) -> Thread:
        """Approve, deny or edit the waiting action."""
        decision = ApprovalDecision(**body.model_dump(exclude={"request_id"}))
        return await conversations.decide(thread_id, body.request_id, decision)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def page_headers(request: Request, call_next: Callable) -> Any:
        response = await call_next(request)
        if request.url.path in ("/", "/review") or request.url.path.startswith("/static/"):
            response.headers.update(PAGE_HEADERS)
        return response

    @app.get("/", include_in_schema=False)
    async def chat_page() -> FileResponse:
        return FileResponse(STATIC / "chat.html")

    @app.get("/review", include_in_schema=False)
    async def review_page() -> FileResponse:
        return FileResponse(STATIC / "review.html")

    @app.get("/healthz")
    async def healthz(conversations: Service) -> dict[str, Any]:
        return {"status": "ok", "domains": conversations.domains}

    def on_error(error: type[Exception], status: int, text: str | None = None) -> None:
        @app.exception_handler(error)
        async def handle(_: Request, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": text or str(exc)}, status)

    on_error(ThreadNotFoundError, 404)
    on_error(ConflictError, 409)
    on_error(UnusableDecisionError, 422)
    on_error(openai.OpenAIError, 502, "The model is unavailable. Try again.")
    return app


def __getattr__(name: str) -> FastAPI:
    """Build `app` when uvicorn asks for it, so importing this module needs no API key."""
    if name == "app":
        return create_app()
    raise AttributeError(name)
