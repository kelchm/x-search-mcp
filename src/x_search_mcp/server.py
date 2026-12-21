"""FastMCP server and Streamable HTTP app for x-search-mcp."""

from __future__ import annotations

import asyncio
import hmac
import logging
import math
import sys
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from pydantic import StrictFloat, StrictInt
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from x_search_mcp import __version__
from x_search_mcp.auth import TokenManager
from x_search_mcp.client import XAIResponsesClient
from x_search_mcp.config import (
    DEFAULT_SYNC_WAIT_SECS,
    get_backend,
    get_bearer_token,
    get_http_host,
    get_http_port,
    get_http_timeout_secs,
    get_job_ttl_secs,
    get_max_concurrent_requests,
    get_progress_interval_secs,
    get_rate_limit_cooldown_secs,
    get_stream_enabled,
    get_sync_wait_secs,
    get_transport,
    is_loopback_host,
)
from x_search_mcp.errors import AuthExpiredError, ValidationError, XSearchError
from x_search_mcp.jobs import ProgressCallback, ProgressUpdate, SearchJobStore

logger = logging.getLogger(__name__)

_UNSET = object()

SERVER_INSTRUCTIONS = (
    "Read-only MCP server for searching and reading public X (Twitter) posts via xAI's "
    "Responses API x_search tool. Exposes x_search, x_read_thread, and x_search_result only. "
    "If x_search or x_read_thread returns status='running' with a job_id, call "
    "x_search_result(job_id=...) to wait for and retrieve the final result."
)

_READ_ONLY_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": True,
}


class BearerTokenMiddleware:
    """Optional constant-time Bearer auth middleware for standalone HTTP deployments.

    Only enforces HTTP 401 when ``X_SEARCH_MCP_BEARER_TOKEN`` is explicitly configured.
    Always leaves ``GET /healthz`` accessible for Kubernetes liveness/readiness probes.
    """

    def __init__(self, app: ASGIApp, *, token: str) -> None:
        cleaned = token.strip()
        if not cleaned:
            raise ValueError("Bearer token must be non-empty.")
        self.app = app
        self._expected_bytes = cleaned.encode("utf-8")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "").upper()
        if path == "/healthz" and method in ("GET", "HEAD"):
            await self.app(scope, receive, send)
            return

        auth_value = b""
        for name, value in scope.get("headers", ()):
            if name.lower() == b"authorization":
                auth_value = value.strip()
                break

        authorized = False
        parts = auth_value.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == b"bearer":
            provided = parts[1].strip()
            authorized = hmac.compare_digest(provided, self._expected_bytes)

        if not authorized:
            response = JSONResponse(
                {"error": "unauthorized"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


@asynccontextmanager
async def _progress_heartbeat(
    ctx: Context | None,
    *,
    interval_secs: float,
    label: str,
    message_fn: Callable[[], str | None] | None = None,
) -> AsyncIterator[None]:
    """Emit periodic MCP ``notifications/progress`` ticks while waiting on xAI.

    When the caller supplied ``_meta.progressToken``, ticks stream over SSE (even in
    ``stateless_http=True`` mode), keeping reverse proxies alive and resetting client
    deadlines that honor ``resetTimeoutOnProgress``. Without a token, FastMCP treats
    ``report_progress`` as a no-op.
    """
    if ctx is None or interval_secs <= 0:
        yield
        return

    started = time.monotonic()

    async def _ticker() -> None:
        step = 0
        while True:
            await asyncio.sleep(interval_secs)
            step += 1
            elapsed = int(time.monotonic() - started)
            live = message_fn() if message_fn is not None else None
            msg = (
                f"{label}: {live} ({elapsed}s)"
                if live
                else f"{label} in progress ({elapsed}s)..."
            )
            with suppress(Exception):
                await ctx.report_progress(
                    progress=float(step),
                    total=None,
                    message=msg,
                )

    task = asyncio.create_task(_ticker())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def create_mcp_server(
    *,
    client: XAIResponsesClient | None = None,
    job_store: SearchJobStore | None = None,
    progress_interval_secs: float | None = None,
    sync_wait_secs: float | None = None,
) -> FastMCP:
    """Construct a FastMCP server exposing read-only X tools.

    Exposes ``x_search``, ``x_read_thread``, and ``x_search_result``. Never touches
    ``auth.x.ai`` or ``api.x.ai`` at creation, ``initialize``, or ``tools/list`` time —
    credentials are loaded lazily on tool invocation.
    """
    xai_client = client or XAIResponsesClient()
    default_max_running = max(xai_client._resolve_max_concurrent() * 4, 8)
    store = job_store or SearchJobStore(
        ttl_secs=get_job_ttl_secs(),
        max_running_jobs=default_max_running,
    )

    if progress_interval_secs is not None:
        if not math.isfinite(progress_interval_secs) or progress_interval_secs < 0:
            raise ValueError("progress_interval_secs must be a finite number >= 0.")
        resolved_progress_interval = float(progress_interval_secs)
    else:
        resolved_progress_interval = get_progress_interval_secs()

    if sync_wait_secs is not None:
        if not math.isfinite(sync_wait_secs) or sync_wait_secs < 0:
            raise ValueError("sync_wait_secs must be a finite number >= 0.")
        resolved_sync_wait = float(sync_wait_secs)
    else:
        resolved_sync_wait = get_sync_wait_secs()

    @asynccontextmanager
    async def _lifespan(_server: FastMCP) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await store.aclose()
            await xai_client.token_manager.aclose()

    mcp = FastMCP(
        name="x-search-mcp",
        version=__version__,
        instructions=SERVER_INSTRUCTIONS,
        lifespan=_lifespan,
    )

    @mcp.custom_route("/healthz", methods=["GET", "HEAD"])
    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"}, status_code=200)

    @mcp.tool(name="x_search", annotations=_READ_ONLY_ANNOTATIONS)
    async def x_search(
        query: str,
        depth: Literal["quick", "standard", "deep"] = "standard",
        sort: Literal["mixed", "top", "latest"] = "mixed",
        allowed_x_handles: list[str] | None = None,
        excluded_x_handles: list[str] | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        enable_image_understanding: bool = False,
        enable_video_understanding: bool = False,
        model: str | None = None,
        max_turns: int | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Search public X posts via xAI's x_search tool.

        Keep each query focused on a single topic or angle rather than packing many
        unrelated topics into one prompt—focused queries yield higher recall and avoid
        triggering upstream X search rate limits.

        Waits synchronously up to the server's sync-wait deadline (default 45s) and returns
        the complete result directly when finished. If xAI is still running at the deadline,
        returns ``{"status": "running", "job_id": "..."}`` so you can call
        ``x_search_result(job_id=...)`` without hitting 60s MCP gateway/client timeouts.

        Args:
            query: Search query or research question about public X posts.
            depth: Search depth preset: ``quick`` (grok-4.5, low, 2 turns),
                ``standard`` (grok-4.5, medium, 3 turns), or ``deep`` (grok-4.5, high, 5 turns).
            sort: Search mode guidance: ``mixed`` (default; combines ``Top`` keyword and
                semantic/``Latest`` discovery when ``max_turns >= 2``, or prefers ``Top`` with
                1 turn), ``top`` (high-engagement posts), or ``latest`` (most recent posts).
            allowed_x_handles: Optional allowlist of up to 20 X handles (with or without ``@``).
                Cannot be combined with ``excluded_x_handles``.
            excluded_x_handles: Optional denylist of up to 20 X handles (with or without ``@``).
                Cannot be combined with ``allowed_x_handles``.
            from_date: Optional inclusive UTC start date (``YYYY-MM-DD``).
            to_date: Optional inclusive UTC end date (``YYYY-MM-DD``). Automatically converted to
                exclusive ``+1 day`` when sent to xAI.
            enable_image_understanding: Enable image analysis on returned posts.
            enable_video_understanding: Enable video analysis on returned posts.
            model: Optional xAI model override (e.g., ``grok-4.5``, ``grok-4.3``, ``grok-4.7``).
            max_turns: Optional server-side search turn budget (1..12).
        """
        latest_progress: list[str] = []

        def _track_progress(update: ProgressUpdate) -> None:
            latest_progress[:] = [update.message]

        def _run(on_progress: ProgressCallback) -> Any:
            return xai_client.x_search(
                query=query,
                depth=depth,
                sort=sort,
                allowed_x_handles=allowed_x_handles,
                excluded_x_handles=excluded_x_handles,
                from_date=from_date,
                to_date=to_date,
                enable_image_understanding=enable_image_understanding,
                enable_video_understanding=enable_video_understanding,
                model=model,
                max_turns=max_turns,
                on_progress=on_progress,
            )

        try:
            async with _progress_heartbeat(
                ctx,
                interval_secs=resolved_progress_interval,
                label=f"x_search ({depth})",
                message_fn=lambda: latest_progress[0] if latest_progress else None,
            ):
                if resolved_sync_wait > 0:
                    return await store.start_and_wait(
                        _run,
                        operation="x_search",
                        wait_secs=resolved_sync_wait,
                        on_progress=_track_progress,
                    )
                return await _run(_track_progress)
        except AuthExpiredError as exc:
            # Surface upstream auth expiry as an MCP tool error over HTTP 200 (never HTTP 401).
            raise ToolError(str(exc)) from None
        except XSearchError as exc:
            raise ToolError(str(exc)) from None

    @mcp.tool(name="x_read_thread", annotations=_READ_ONLY_ANNOTATIONS)
    async def x_read_thread(
        post_url_or_id: str,
        question: str | None = None,
        enable_image_understanding: bool = False,
        enable_video_understanding: bool = False,
        model: str | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Extract a specific X post along with parent posts, quoted posts, and key replies.

        Strictly extractive: reports only what is explicitly stated in the fetched thread
        without inferring external facts from author bios or background knowledge. Note that
        xAI's upstream ``x_thread_fetch`` may return raw ``https://t.co/...`` shortlinks when
        expanded URL metadata is unavailable; those are preserved verbatim.

        If the fetch does not finish within the server's sync-wait deadline (default 45s),
        returns ``{"status": "running", "job_id": "..."}`` for retrieval via
        ``x_search_result(job_id=...)``.

        Args:
            post_url_or_id: Full ``x.com`` / ``twitter.com`` status URL or numeric status ID.
            question: Optional focus question to extract answers for from the fetched thread text.
            enable_image_understanding: Enable image analysis for media attached to the thread.
            enable_video_understanding: Enable video analysis for media attached to the thread.
            model: Optional xAI model override (default ``grok-4.3``).
        """
        latest_progress: list[str] = []

        def _track_progress(update: ProgressUpdate) -> None:
            latest_progress[:] = [update.message]

        def _run(on_progress: ProgressCallback) -> Any:
            return xai_client.x_read_thread(
                post_url_or_id=post_url_or_id,
                question=question,
                enable_image_understanding=enable_image_understanding,
                enable_video_understanding=enable_video_understanding,
                model=model,
                on_progress=on_progress,
            )

        try:
            async with _progress_heartbeat(
                ctx,
                interval_secs=resolved_progress_interval,
                label="x_read_thread",
                message_fn=lambda: latest_progress[0] if latest_progress else None,
            ):
                if resolved_sync_wait > 0:
                    return await store.start_and_wait(
                        _run,
                        operation="x_read_thread",
                        wait_secs=resolved_sync_wait,
                        on_progress=_track_progress,
                    )
                return await _run(_track_progress)
        except AuthExpiredError as exc:
            raise ToolError(str(exc)) from None
        except XSearchError as exc:
            raise ToolError(str(exc)) from None

    @mcp.tool(name="x_search_result", annotations=_READ_ONLY_ANNOTATIONS)
    async def x_search_result(
        job_id: str,
        wait_secs: StrictFloat | StrictInt | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Wait for and retrieve the result of a long-running ``x_search`` or ``x_read_thread``.

        Call this tool when ``x_search`` or ``x_read_thread`` returned
        ``{"status": "running", "job_id": "..."}``. Returns the completed result payload as
        soon as it finishes (note: a completed response may carry ``status: "incomplete"`` if
        xAI hit a token limit), or another ``status: "running"`` snapshot if still running.
        Safe to call more than once for a completed job until TTL or capacity eviction.

        Args:
            job_id: The ``job_id`` returned by an earlier ``x_search`` or ``x_read_thread`` call.
            wait_secs: Optional seconds to wait before returning (default and max: server
                sync-wait deadline, typically 45s; larger values are silently clamped so
                polls stay under 60s gateway timeouts; ``0`` performs a non-blocking check).
        """
        max_wait = resolved_sync_wait if resolved_sync_wait > 0 else DEFAULT_SYNC_WAIT_SECS
        if wait_secs is None:
            effective_wait = max_wait
        else:
            if (
                isinstance(wait_secs, bool)
                or not isinstance(wait_secs, (int, float))
                or not math.isfinite(wait_secs)
                or wait_secs < 0
            ):
                raise ToolError("wait_secs must be a finite non-negative number.")
            effective_wait = min(float(wait_secs), max_wait)

        cleaned_job_id = job_id.strip() if isinstance(job_id, str) else ""

        def _current_job_progress() -> str | None:
            job = store.get(cleaned_job_id) if cleaned_job_id else None
            return job.progress if job is not None else None

        try:
            async with _progress_heartbeat(
                ctx,
                interval_secs=resolved_progress_interval,
                label="x_search_result",
                message_fn=_current_job_progress,
            ):
                return await store.wait_for_result(job_id, wait_secs=effective_wait)
        except AuthExpiredError as exc:
            raise ToolError(str(exc)) from None
        except (ValidationError, XSearchError) as exc:
            raise ToolError(str(exc)) from None

    return mcp


def create_http_app(
    *,
    mcp: FastMCP | None = None,
    client: XAIResponsesClient | None = None,
    bearer_token: str | object | None = _UNSET,
    host_origin_protection: Literal[False, True, "auto"] = False,
) -> Starlette:
    """Build the stateless Streamable HTTP ASGI application for MCP gateways/MCPHub.

    Key invariants:
    - ``stateless_http=True`` (no sticky sessions or stale ``mcp-session-id`` 404s)
    - Serves ``/mcp`` directly with ``redirect_slashes=False`` (zero 3xx redirects)
    - Serves ``GET/HEAD /healthz`` with HTTP 200 even when unauthenticated
    - Enforces HTTP 401 strictly for optional ``X_SEARCH_MCP_BEARER_TOKEN`` mismatch
    - Enables Host/Origin DNS-rebinding protection when ``host_origin_protection="auto"``
      (used automatically for loopback binds in ``run_server``)
    """
    server = mcp or create_mcp_server(client=client)
    resolved_token = get_bearer_token() if bearer_token is _UNSET else bearer_token
    if isinstance(resolved_token, str):
        stripped_token = resolved_token.strip()
        if not stripped_token:
            raise ValueError("bearer_token must not be whitespace-only.")
        resolved_token = stripped_token
    middleware = (
        [Middleware(BearerTokenMiddleware, token=resolved_token)]
        if isinstance(resolved_token, str) and resolved_token
        else None
    )
    app = server.http_app(
        path="/mcp",
        stateless_http=True,
        middleware=middleware,
        host_origin_protection=host_origin_protection,
    )
    app.router.redirect_slashes = False
    return app


def run_server(
    *,
    transport: str | None = None,
    host: str | None = None,
    port: int | None = None,
    token_cache: Path | None = None,
) -> None:
    """Run the MCP server using either ``stdio`` or stateless Streamable ``http``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    raw_transport = (transport or get_transport()).strip().lower()
    if raw_transport not in ("stdio", "http", "streamable-http"):
        raise ValueError(
            f"Unsupported transport {raw_transport!r}. Expected 'stdio' or 'http'."
        )

    # Validate runtime config eagerly so misconfigurations fail fast at startup.
    backend = get_backend()
    timeout_secs = get_http_timeout_secs()
    max_concurrent = get_max_concurrent_requests()
    cooldown_secs = get_rate_limit_cooldown_secs()
    progress_interval = get_progress_interval_secs()
    sync_wait = get_sync_wait_secs()
    job_ttl = get_job_ttl_secs()
    stream_enabled = get_stream_enabled()

    token_manager = TokenManager(cache_path=token_cache)
    xai_client = XAIResponsesClient(
        token_manager=token_manager,
        backend=backend,
        timeout_secs=timeout_secs,
        max_concurrent=max_concurrent,
        rate_limit_cooldown_secs=cooldown_secs,
        stream=stream_enabled,
    )
    job_store = SearchJobStore(
        ttl_secs=job_ttl,
        max_running_jobs=max(max_concurrent * 4, 8),
    )
    mcp = create_mcp_server(
        client=xai_client,
        job_store=job_store,
        progress_interval_secs=progress_interval,
        sync_wait_secs=sync_wait,
    )

    if raw_transport == "stdio":
        mcp.run(transport="stdio", show_banner=False)
        return

    bind_host = host if host is not None else get_http_host()
    bind_port = port if port is not None else get_http_port()
    host_origin_protection: Literal[False, "auto"] = (
        "auto" if is_loopback_host(bind_host) else False
    )
    app = create_http_app(mcp=mcp, host_origin_protection=host_origin_protection)
    logger.info(
        "Starting x-search-mcp stateless Streamable HTTP server on http://%s:%d/mcp",
        bind_host,
        bind_port,
    )
    uvicorn.run(
        app,
        host=bind_host,
        port=bind_port,
        lifespan="on",
        timeout_graceful_shutdown=5,
        log_level="info",
    )
