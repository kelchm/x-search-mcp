"""Error hierarchy for x-search-mcp."""

from __future__ import annotations


class XSearchError(Exception):
    """Base error for x-search-mcp."""


class ValidationError(XSearchError):
    """Invalid caller input."""


class UntrustedEndpointError(XSearchError):
    """An OAuth/OIDC endpoint failed HTTPS or x.ai host-pinning checks."""


class AuthExpiredError(XSearchError):
    """Upstream xAI OAuth credentials are missing, expired, or revoked.

    Messages are always prefixed with ``AUTH_EXPIRED: `` so MCP clients and
    gateways can distinguish upstream auth expiry (returned as an MCP tool
    error over HTTP 200) from HTTP transport auth errors.
    """

    def __init__(self, message: str) -> None:
        normalized = message if message.startswith("AUTH_EXPIRED:") else f"AUTH_EXPIRED: {message}"
        super().__init__(normalized)


class EntitlementError(XSearchError):
    """Upstream xAI returned HTTP 403 (subscription tier / entitlement denied)."""


class RateLimitError(XSearchError):
    """Upstream xAI returned HTTP 429 or internal x_search rate-limit failure."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: str | None = None,
        internal: bool = False,
    ) -> None:
        self.retry_after = retry_after
        self.internal = internal
        super().__init__(message)


class UpstreamAPIError(XSearchError):
    """Unexpected upstream error from xAI APIs."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)
