"""Configuration, constants, and model presets for x-search-mcp."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from x_search_mcp import __version__

# --- OAuth2 / OIDC (`auth.x.ai`) ---

OAUTH_ISSUER = "https://auth.x.ai"
OAUTH_DISCOVERY_URL = f"{OAUTH_ISSUER}/.well-known/openid-configuration"
OAUTH_FALLBACK_DEVICE_ENDPOINT = f"{OAUTH_ISSUER}/oauth2/device/code"
OAUTH_FALLBACK_TOKEN_ENDPOINT = f"{OAUTH_ISSUER}/oauth2/token"
OAUTH_FALLBACK_REVOKE_ENDPOINT = f"{OAUTH_ISSUER}/oauth2/revoke"
OAUTH_CLIENT_ID = "b1a00492-073a-47ea-816f-4c329264a828"
OAUTH_SCOPE = "openid profile email offline_access grok-cli:access api:access"

PROACTIVE_REFRESH_LEEWAY_SECS = 120
REACTIVE_REFRESH_DEDUP_WINDOW_SECS = 20.0

# --- Upstream xAI endpoints ---

XAI_API_RESPONSES_URL = "https://api.x.ai/v1/responses"
XAI_PROXY_RESPONSES_URL = "https://cli-chat-proxy.grok.com/v1/responses"
XAI_BILLING_URL = "https://cli-chat-proxy.grok.com/v1/billing?format=credits"

GROK_SHELL_VERSION = "1.0.100"

# --- Supported models and presets ---

Depth = Literal["quick", "standard", "deep"]
SortMode = Literal["mixed", "top", "latest"]
Backend = Literal["api", "proxy"]
Transport = Literal["stdio", "http"]

SORT_MODES: tuple[str, ...] = ("mixed", "top", "latest")

MIN_MAX_TURNS = 1
MAX_MAX_TURNS = 12
MAX_X_HANDLES = 20


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    supports_reasoning: bool
    allowed_efforts: tuple[str, ...]
    is_multi_agent: bool = False


MODEL_SPECS: dict[str, ModelSpec] = {
    "grok-4.3": ModelSpec(
        model_id="grok-4.3",
        supports_reasoning=True,
        allowed_efforts=("none", "low", "medium", "high"),
    ),
    "grok-4.5": ModelSpec(
        model_id="grok-4.5",
        supports_reasoning=True,
        allowed_efforts=("low", "medium", "high"),
    ),
    "grok-4.6": ModelSpec(
        model_id="grok-4.6",
        supports_reasoning=True,
        allowed_efforts=("low", "medium", "high", "xhigh"),
    ),
    "grok-4.7": ModelSpec(
        model_id="grok-4.7",
        supports_reasoning=True,
        allowed_efforts=("low", "medium", "high", "xhigh"),
    ),
    "grok-4.20-0309-reasoning": ModelSpec(
        model_id="grok-4.20-0309-reasoning",
        supports_reasoning=True,
        # xAI rejects reasoning.effort on grok-4.20-0309-reasoning with HTTP 400.
        allowed_efforts=(),
    ),
    "grok-4.20-0309-non-reasoning": ModelSpec(
        model_id="grok-4.20-0309-non-reasoning",
        supports_reasoning=False,
        allowed_efforts=(),
    ),
    "grok-4.20-multi-agent-0309": ModelSpec(
        model_id="grok-4.20-multi-agent-0309",
        supports_reasoning=True,
        allowed_efforts=("low", "medium", "high", "xhigh"),
        is_multi_agent=True,
    ),
}

SUPPORTED_MODELS: tuple[str, ...] = tuple(MODEL_SPECS.keys())


@dataclass(frozen=True)
class DepthPreset:
    model: str
    reasoning_effort: str
    max_turns: int
    max_sub_queries: int


DEPTH_PRESETS: dict[str, DepthPreset] = {
    "quick": DepthPreset(model="grok-4.5", reasoning_effort="low", max_turns=2, max_sub_queries=3),
    "standard": DepthPreset(
        model="grok-4.5", reasoning_effort="medium", max_turns=3, max_sub_queries=5
    ),
    "deep": DepthPreset(model="grok-4.5", reasoning_effort="high", max_turns=5, max_sub_queries=8),
}

READ_THREAD_PRESET = DepthPreset(
    model="grok-4.3", reasoning_effort="low", max_turns=2, max_sub_queries=2
)

DEFAULT_MAX_CONCURRENT = 2
DEFAULT_RATE_LIMIT_COOLDOWN_SECS = 15.0
DEFAULT_PROGRESS_INTERVAL_SECS = 5.0
DEFAULT_SYNC_WAIT_SECS = 45.0
DEFAULT_JOB_TTL_SECS = 900.0
DEFAULT_MAX_JOBS = 128


def grok_shell_headers(*, model_override: str | None = None) -> dict[str, str]:
    """Return headers matching the grok-shell client for proxy/billing calls."""
    headers = {
        "User-Agent": f"grok-shell/{GROK_SHELL_VERSION} (x-search-mcp/{__version__})",
        "x-grok-client-identifier": "grok-shell",
        "x-grok-client-version": GROK_SHELL_VERSION,
        "x-grok-client-mode": "interactive",
        "X-XAI-Token-Auth": "xai-grok-cli",
        "x-authenticateresponse": "authenticate-response",
    }
    if model_override:
        headers["x-grok-model-override"] = model_override
    return headers


def get_token_cache_path(override: str | Path | None = None) -> Path:
    """Resolve token cache path from CLI override, env var, or XDG default."""
    if override is not None:
        return Path(override).expanduser()
    env_path = os.getenv("X_SEARCH_MCP_TOKEN_CACHE")
    if env_path:
        return Path(env_path).expanduser()
    xdg = os.getenv("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "x-search-mcp" / "tokens.json"


def get_refresh_token_seed() -> str | None:
    """Return optional declarative refresh token seed from environment."""
    raw = os.getenv("XAI_REFRESH_TOKEN_SEED")
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def get_backend() -> Backend:
    """Return configured xAI backend ('api' or 'proxy')."""
    raw = os.getenv("XAI_BACKEND", "api").strip().lower()
    if raw in ("api", "proxy"):
        return raw  # type: ignore[return-value]
    raise ValueError(f"Unsupported XAI_BACKEND={raw!r}. Expected 'api' or 'proxy'.")


def get_http_timeout_secs() -> float:
    """Return upstream xAI read timeout in seconds (default 120)."""
    raw = os.getenv("X_SEARCH_MCP_HTTP_TIMEOUT_SECS", "120").strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_HTTP_TIMEOUT_SECS={raw!r}: must be a positive number."
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_HTTP_TIMEOUT_SECS={raw!r}: must be a finite number > 0."
        )
    return value


def get_max_concurrent_requests() -> int:
    """Return max concurrent upstream xAI requests (default 2)."""
    raw = os.getenv("X_SEARCH_MCP_MAX_CONCURRENT", str(DEFAULT_MAX_CONCURRENT)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_MAX_CONCURRENT={raw!r}: must be a positive integer."
        ) from exc
    if value < 1:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_MAX_CONCURRENT={raw!r}: must be at least 1."
        )
    return value


def get_rate_limit_cooldown_secs() -> float:
    """Return adaptive cooldown window in seconds after 429/1015 (default 15; 0 disables)."""
    raw = os.getenv(
        "X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS",
        str(DEFAULT_RATE_LIMIT_COOLDOWN_SECS),
    ).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS={raw!r}: must be a non-negative number."
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS={raw!r}: "
            "must be a finite number >= 0."
        )
    return value


def get_progress_interval_secs() -> float:
    """Return MCP progress notification heartbeat interval in seconds (default 5; 0 disables)."""
    raw = os.getenv(
        "X_SEARCH_MCP_PROGRESS_INTERVAL_SECS",
        str(DEFAULT_PROGRESS_INTERVAL_SECS),
    ).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_PROGRESS_INTERVAL_SECS={raw!r}: must be a non-negative number."
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_PROGRESS_INTERVAL_SECS={raw!r}: must be a finite number >= 0."
        )
    return value


def get_sync_wait_secs() -> float:
    """Return sync-wait deadline before async job handoff in seconds (default 45; 0 disables)."""
    raw = os.getenv(
        "X_SEARCH_MCP_SYNC_WAIT_SECS",
        str(DEFAULT_SYNC_WAIT_SECS),
    ).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_SYNC_WAIT_SECS={raw!r}: must be a non-negative number."
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_SYNC_WAIT_SECS={raw!r}: must be a finite number >= 0."
        )
    return value


def get_job_ttl_secs() -> float:
    """Return retention TTL in seconds for completed/failed async jobs (default 900)."""
    raw = os.getenv(
        "X_SEARCH_MCP_JOB_TTL_SECS",
        str(DEFAULT_JOB_TTL_SECS),
    ).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_JOB_TTL_SECS={raw!r}: must be a positive number."
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"Invalid X_SEARCH_MCP_JOB_TTL_SECS={raw!r}: must be a finite number > 0."
        )
    return value


def get_stream_enabled() -> bool:
    """Return whether upstream xAI Responses calls use SSE streaming (default True)."""
    raw = os.getenv("X_SEARCH_MCP_STREAM", "true").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid X_SEARCH_MCP_STREAM={raw!r}: expected a boolean (true/false, 1/0)."
    )


def get_transport() -> Transport:
    """Return configured MCP transport ('stdio' or 'http')."""
    raw = os.getenv("X_SEARCH_MCP_TRANSPORT", "stdio").strip().lower()
    if raw == "stdio":
        return "stdio"
    if raw in ("http", "streamable-http"):
        return "http"
    raise ValueError(
        f"Unsupported X_SEARCH_MCP_TRANSPORT={raw!r}. Expected 'stdio' or 'http'."
    )


def get_http_host() -> str:
    return os.getenv("X_SEARCH_MCP_HOST", "127.0.0.1").strip() or "127.0.0.1"


def get_http_port() -> int:
    raw = os.getenv("X_SEARCH_MCP_PORT", "8000").strip()
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid X_SEARCH_MCP_PORT={raw!r}: must be an integer.") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid X_SEARCH_MCP_PORT={port}: must be between 1 and 65535.")
    return port


def is_loopback_host(host: str) -> bool:
    """Return True if ``host`` refers to a local loopback interface."""
    normalized = host.strip().lower().strip("[]")
    return normalized in ("127.0.0.1", "localhost", "::1")


def get_bearer_token() -> str | None:
    """Return optional HTTP bearer token for standalone HTTP deployments.

    Strips leading/trailing whitespace (such as trailing newlines from mounted
    Kubernetes secrets) and fails closed if set to whitespace-only.
    """
    raw = os.getenv("X_SEARCH_MCP_BEARER_TOKEN")
    if raw is None or raw == "":
        return None
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError(
            "X_SEARCH_MCP_BEARER_TOKEN is set to whitespace-only; unset it to disable "
            "Bearer auth or provide a non-empty token."
        )
    return cleaned
