"""OAuth2 (`auth.x.ai`) device-code flow and cross-process token lifecycle."""

from __future__ import annotations

import asyncio
import base64
import fcntl
import hashlib
import json
import logging
import os
import secrets
import sys
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from x_search_mcp.config import (
    OAUTH_CLIENT_ID,
    OAUTH_DISCOVERY_URL,
    OAUTH_FALLBACK_DEVICE_ENDPOINT,
    OAUTH_FALLBACK_REVOKE_ENDPOINT,
    OAUTH_FALLBACK_TOKEN_ENDPOINT,
    OAUTH_SCOPE,
    PROACTIVE_REFRESH_LEEWAY_SECS,
    REACTIVE_REFRESH_DEDUP_WINDOW_SECS,
    XAI_BILLING_URL,
    get_refresh_token_seed,
    get_token_cache_path,
    grok_shell_headers,
)
from x_search_mcp.errors import AuthExpiredError, UntrustedEndpointError, UpstreamAPIError

logger = logging.getLogger(__name__)

_UNSET = object()


@dataclass(frozen=True)
class OAuthEndpoints:
    device_authorization_endpoint: str = OAUTH_FALLBACK_DEVICE_ENDPOINT
    token_endpoint: str = OAUTH_FALLBACK_TOKEN_ENDPOINT
    revocation_endpoint: str = OAUTH_FALLBACK_REVOKE_ENDPOINT


@dataclass(frozen=True)
class DeviceAuthorization:
    device_code: str
    user_code: str
    verification_uri: str
    verification_uri_complete: str | None
    expires_in: int
    interval: int


@dataclass
class TokenState:
    access_token: str | None
    refresh_token: str | None
    expires_at: int
    refreshed_at: float = 0.0
    token_type: str = "Bearer"
    scope: str | None = None
    seed_sha256: str | None = None

    def effective_expires_at(self) -> int:
        """Return JWT ``exp`` claim when present, otherwise stored ``expires_at``."""
        return get_token_expiry(self.access_token, self.expires_at)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "token_type": self.token_type,
            "expires_at": int(self.expires_at),
            "refreshed_at": float(self.refreshed_at),
        }
        if self.scope:
            payload["scope"] = self.scope
        if self.seed_sha256:
            payload["seed_sha256"] = self.seed_sha256
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenState:
        if not isinstance(data, dict):
            raise ValueError("Token cache JSON root must be an object.")
        access_token = data.get("access_token")
        refresh_token = data.get("refresh_token")
        raw_exp = data.get("expires_at", 0)
        try:
            expires_at = int(raw_exp) if raw_exp is not None else 0
        except (TypeError, ValueError):
            expires_at = 0
        raw_refreshed = data.get("refreshed_at", 0.0)
        try:
            refreshed_at = float(raw_refreshed) if raw_refreshed is not None else 0.0
        except (TypeError, ValueError):
            refreshed_at = 0.0
        return cls(
            access_token=access_token if isinstance(access_token, str) and access_token else None,
            refresh_token=(
                refresh_token if isinstance(refresh_token, str) and refresh_token else None
            ),
            expires_at=expires_at,
            refreshed_at=refreshed_at,
            token_type=str(data.get("token_type") or "Bearer"),
            scope=data.get("scope") if isinstance(data.get("scope"), str) else None,
            seed_sha256=(
                data.get("seed_sha256") if isinstance(data.get("seed_sha256"), str) else None
            ),
        )


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


_VERIFICATION_URI_DOMAINS = ("x.ai", "grok.com", "x.com")


def validate_xai_endpoint(
    url: str,
    *,
    label: str = "endpoint",
    allowed_domains: tuple[str, ...] = ("x.ai",),
) -> str:
    """Validate a URL is HTTPS on ``allowed_domains`` (default ``x.ai`` / ``*.x.ai``)."""
    if not isinstance(url, str) or not url.strip():
        raise UntrustedEndpointError(f"Invalid OAuth {label}: empty URL.")
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme.lower() != "https":
        raise UntrustedEndpointError(
            f"Refusing non-HTTPS OAuth {label}: {url!r}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise UntrustedEndpointError(
            f"Refusing OAuth {label} containing userinfo: {url!r}"
        )
    if parsed.port not in (None, 443):
        raise UntrustedEndpointError(
            f"Refusing OAuth {label} with non-443 port: {url!r}"
        )
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or not any(
        host == domain or host.endswith(f".{domain}") for domain in allowed_domains
    ):
        allowed_str = ", ".join(f"{d} / *.{d}" for d in allowed_domains)
        raise UntrustedEndpointError(
            f"Refusing OAuth {label} on untrusted host {host!r} (must be {allowed_str}): {url!r}"
        )
    return url.strip()


def decode_jwt_payload(token: str | None) -> dict[str, Any] | None:
    """Decode a JWT's JSON payload without verifying signature (for expiry/metadata)."""
    if not token or not isinstance(token, str):
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    payload_b64 = parts[1]
    padding = "=" * (-len(payload_b64) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload_b64 + padding)
        parsed = json.loads(decoded.decode("utf-8"))
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def get_token_expiry(access_token: str | None, fallback_expires_at: int | None = None) -> int:
    """Extract numeric ``exp`` claim from JWT if available, else fall back."""
    claims = decode_jwt_payload(access_token)
    if claims is not None:
        exp = claims.get("exp")
        if isinstance(exp, (int, float)) and not isinstance(exp, bool):
            return int(exp)
    if fallback_expires_at is not None:
        return int(fallback_expires_at)
    return 0


def should_open_browser(*, no_open: bool = False) -> bool:
    """Return True when a local interactive desktop browser can be opened."""
    if no_open:
        return False
    # Never attempt browser launch inside containers or Kubernetes pods.
    if (
        Path("/.dockerenv").exists()
        or Path("/run/.containerenv").exists()
        or os.getenv("KUBERNETES_SERVICE_HOST")
    ):
        return False
    # Never attempt browser launch over SSH.
    if os.getenv("SSH_CONNECTION") or os.getenv("SSH_CLIENT") or os.getenv("SSH_TTY"):
        return False
    if sys.platform == "darwin":
        return True
    if sys.platform.startswith("linux"):
        return bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
    if sys.platform == "win32":
        return True
    return False


async def discover_oauth_endpoints(http_client: httpx.AsyncClient) -> OAuthEndpoints:
    """Fetch OIDC discovery metadata and enforce HTTPS + ``*.x.ai`` host pinning.

    Falls back to pinned ``https://auth.x.ai/oauth2/*`` endpoints if discovery
    is unreachable or omits optional endpoints. Raises ``UntrustedEndpointError``
    if a discovered endpoint points to a non-HTTPS or non-``x.ai`` host.
    """
    validate_xai_endpoint(OAUTH_DISCOVERY_URL, label="discovery_url")
    try:
        resp = await http_client.get(OAUTH_DISCOVERY_URL, timeout=15.0)
    except httpx.HTTPError as exc:
        logger.debug("OIDC discovery network failure (%s); using fallback endpoints.", exc)
        return OAuthEndpoints()

    if resp.status_code != 200:
        logger.debug(
            "OIDC discovery returned HTTP %s; using fallback endpoints.", resp.status_code
        )
        return OAuthEndpoints()

    try:
        doc = resp.json()
    except ValueError:
        logger.debug("OIDC discovery returned non-JSON; using fallback endpoints.")
        return OAuthEndpoints()

    if not isinstance(doc, dict):
        return OAuthEndpoints()

    def _pick(key: str, fallback: str) -> str:
        raw = doc.get(key)
        if raw is None:
            return validate_xai_endpoint(fallback, label=key)
        return validate_xai_endpoint(raw, label=key)

    return OAuthEndpoints(
        device_authorization_endpoint=_pick(
            "device_authorization_endpoint", OAUTH_FALLBACK_DEVICE_ENDPOINT
        ),
        token_endpoint=_pick("token_endpoint", OAUTH_FALLBACK_TOKEN_ENDPOINT),
        revocation_endpoint=_pick("revocation_endpoint", OAUTH_FALLBACK_REVOKE_ENDPOINT),
    )


def write_token_file_atomic(cache_path: Path, state: TokenState) -> None:
    """Atomically persist ``TokenState`` to ``cache_path`` with mode ``0600``."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{cache_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    tmp_path = cache_path.parent / tmp_name
    payload = json.dumps(state.to_dict(), indent=2) + "\n"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with suppress(OSError):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, cache_path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def read_token_file(cache_path: Path) -> TokenState | None:
    """Read and parse ``tokens.json``, returning None if missing."""
    try:
        raw = cache_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        parsed = json.loads(raw)
        return TokenState.from_dict(parsed)
    except (json.JSONDecodeError, ValueError) as exc:
        raise AuthExpiredError(
            f"Token cache at {cache_path} is corrupted ({exc}). "
            f"Delete it and run `x-search-mcp login`."
        ) from exc


def _token_state_from_oauth_response(
    data: dict[str, Any],
    *,
    now: float,
    previous_refresh_token: str | None = None,
    seed_sha256: str | None = None,
) -> TokenState:
    access_token = data.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        raise AuthExpiredError(
            "OAuth token response was missing access_token. Run `x-search-mcp login`."
        )
    refresh_token = data.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        refresh_token = previous_refresh_token

    raw_expires_in = data.get("expires_in")
    fallback_exp = (
        int(now) + int(raw_expires_in)
        if isinstance(raw_expires_in, (int, float)) and not isinstance(raw_expires_in, bool)
        else int(now) + 3600
    )
    expires_at = get_token_expiry(access_token, fallback_exp)
    scope = data.get("scope") if isinstance(data.get("scope"), str) else OAUTH_SCOPE
    token_type = str(data.get("token_type") or "Bearer")
    return TokenState(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_at=expires_at,
        refreshed_at=now,
        token_type=token_type,
        scope=scope,
        seed_sha256=seed_sha256,
    )


class TokenManager:
    """Cross-process-safe OAuth2 token cache, hot-reloader, and refresher."""

    def __init__(
        self,
        *,
        cache_path: Path | None = None,
        refresh_token_seed: str | object | None = _UNSET,
        http_client: httpx.AsyncClient | None = None,
        proactive_leeway_secs: int = PROACTIVE_REFRESH_LEEWAY_SECS,
        reactive_dedup_window_secs: float = REACTIVE_REFRESH_DEDUP_WINDOW_SECS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._explicit_cache_path = cache_path
        self._explicit_seed = refresh_token_seed
        self._external_http_client = http_client
        self._proactive_leeway_secs = proactive_leeway_secs
        self._reactive_dedup_window_secs = reactive_dedup_window_secs
        self._clock = clock

        self._async_lock = asyncio.Lock()
        self._state: TokenState | None = None
        self._file_sig: tuple[int, int, int] | None = None
        self._endpoints: OAuthEndpoints | None = None
        self._warned_unwritable = False

    @property
    def cache_path(self) -> Path:
        return get_token_cache_path(self._explicit_cache_path)

    @property
    def lock_path(self) -> Path:
        return Path(f"{self.cache_path}.lock")

    def _get_seed(self) -> str | None:
        if self._explicit_seed is _UNSET:
            return get_refresh_token_seed()
        if isinstance(self._explicit_seed, str):
            stripped = self._explicit_seed.strip()
            return stripped or None
        return None

    def _stat_cache(self) -> tuple[int, int, int] | None:
        try:
            st = self.cache_path.stat()
        except FileNotFoundError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino)

    @asynccontextmanager
    async def _http_client(self) -> AsyncIterator[httpx.AsyncClient]:
        if self._external_http_client is not None:
            yield self._external_http_client
            return
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
            yield client

    @asynccontextmanager
    async def _locked(self, *, require_writable: bool = False) -> AsyncIterator[None]:
        async with self._async_lock:
            lock_fd: int | None = None
            locked = False
            try:
                self.lock_path.parent.mkdir(parents=True, exist_ok=True)
                lock_fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                await asyncio.to_thread(fcntl.flock, lock_fd, fcntl.LOCK_EX)
                locked = True
            except OSError as exc:
                if lock_fd is not None:
                    with suppress(OSError):
                        os.close(lock_fd)
                    lock_fd = None
                if require_writable:
                    raise
                if not self._warned_unwritable:
                    logger.warning(
                        "Unable to acquire cross-process lock %s (%s); continuing with "
                        "in-process locking only.",
                        self.lock_path,
                        exc,
                    )
                    self._warned_unwritable = True
            except BaseException:
                if lock_fd is not None:
                    with suppress(OSError):
                        os.close(lock_fd)
                raise
            try:
                yield
            finally:
                if lock_fd is not None:
                    try:
                        if locked:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(lock_fd)

    async def _get_endpoints(self, client: httpx.AsyncClient) -> OAuthEndpoints:
        if self._endpoints is None:
            self._endpoints = await discover_oauth_endpoints(client)
        return self._endpoints

    def _persist_best_effort(self, state: TokenState, *, require_writable: bool = False) -> None:
        try:
            write_token_file_atomic(self.cache_path, state)
            self._file_sig = self._stat_cache()
            self._warned_unwritable = False
        except OSError as exc:
            if require_writable:
                raise
            self._file_sig = self._stat_cache()
            if not self._warned_unwritable:
                logger.warning(
                    "Could not persist token cache to %s (%s); keeping rotated tokens "
                    "in memory for this process.",
                    self.cache_path,
                    exc,
                )
                self._warned_unwritable = True

    async def _exchange_refresh_token(
        self,
        refresh_token: str,
        *,
        seed_sha256: str | None,
    ) -> TokenState:
        async with self._http_client() as client:
            endpoints = await self._get_endpoints(client)
            token_url = validate_xai_endpoint(endpoints.token_endpoint, label="token_endpoint")
            try:
                resp = await client.post(
                    token_url,
                    data={
                        "grant_type": "refresh_token",
                        "client_id": OAUTH_CLIENT_ID,
                        "refresh_token": refresh_token,
                    },
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=30.0,
                )
            except httpx.HTTPError as exc:
                raise UpstreamAPIError(
                    f"Failed to contact xAI OAuth token endpoint: {exc}"
                ) from exc

        if resp.status_code in (400, 401):
            detail = _extract_oauth_error(resp)
            raise AuthExpiredError(
                f"xAI refresh token rejected ({resp.status_code}: {detail}). "
                "Run `x-search-mcp login`."
            )
        if resp.status_code != 200:
            detail = _extract_oauth_error(resp)
            raise UpstreamAPIError(
                f"xAI OAuth token refresh failed ({resp.status_code}: {detail}).",
                status_code=resp.status_code,
            )

        try:
            body = resp.json()
        except ValueError as exc:
            raise UpstreamAPIError("xAI OAuth token endpoint returned invalid JSON.") from exc

        return _token_state_from_oauth_response(
            body,
            now=self._clock(),
            previous_refresh_token=refresh_token,
            seed_sha256=seed_sha256,
        )

    def _needs_seed_adoption(self, state: TokenState | None, seed: str | None) -> bool:
        if not seed:
            return False
        seed_hash = sha256_hex(seed)
        return state is None or state.seed_sha256 != seed_hash

    def _is_access_token_fresh(self, state: TokenState | None, now: float) -> bool:
        if state is None or not state.access_token:
            return False
        return now < (state.effective_expires_at() - self._proactive_leeway_secs)

    async def get_access_token_with_meta(self) -> tuple[str, float]:
        """Return ``(access_token, refreshed_at)``, hot-reloading and refreshing as needed."""
        # Fast path: check in-memory cache against file stat & seed without taking flock.
        async with self._async_lock:
            now = self._clock()
            seed = self._get_seed()
            sig = self._stat_cache()
            if (
                self._state is not None
                and sig == self._file_sig
                and not self._needs_seed_adoption(self._state, seed)
                and self._is_access_token_fresh(self._state, now)
            ):
                assert self._state.access_token is not None
                return self._state.access_token, self._state.refreshed_at

        # Slow path: acquire cross-process flock, reload disk state, adopt seed or refresh.
        async with self._locked():
            now = self._clock()
            seed = self._get_seed()
            disk_state = read_token_file(self.cache_path)

            if self._needs_seed_adoption(disk_state, seed):
                assert seed is not None
                seed_hash = sha256_hex(seed)
                new_state = await self._exchange_refresh_token(seed, seed_sha256=seed_hash)
                self._state = new_state
                self._persist_best_effort(new_state)
                assert new_state.access_token is not None
                return new_state.access_token, new_state.refreshed_at

            if disk_state is not None:
                state = disk_state
                self._state = state
                self._file_sig = self._stat_cache()
            elif self._warned_unwritable and self._state is not None:
                state = self._state
            else:
                self._state = None
                self._file_sig = None
                raise AuthExpiredError(
                    f"Not logged in (no token cache at {self.cache_path}). "
                    "Run `x-search-mcp login`."
                )

            if self._is_access_token_fresh(state, now):
                assert state.access_token is not None
                return state.access_token, state.refreshed_at

            if not state.refresh_token:
                raise AuthExpiredError(
                    "Access token expired and no refresh token is stored. "
                    "Run `x-search-mcp login`."
                )

            new_state = await self._exchange_refresh_token(
                state.refresh_token,
                seed_sha256=state.seed_sha256,
            )
            self._state = new_state
            self._persist_best_effort(new_state)
            assert new_state.access_token is not None
            return new_state.access_token, new_state.refreshed_at

    async def get_access_token(self) -> str:
        token, _ = await self.get_access_token_with_meta()
        return token

    async def force_refresh(
        self,
        *,
        failed_token: str,
        failed_refreshed_at: float | None = None,
    ) -> tuple[str, float]:
        """Force one token refresh after an upstream HTTP 401.

        Skips a redundant refresh if another process already refreshed the cache
        recently (within ``reactive_dedup_window_secs``) or wrote a newer fresh
        token (for example via ``x-search-mcp login``).
        """
        async with self._locked():
            now = self._clock()
            seed = self._get_seed()
            disk_state = read_token_file(self.cache_path)

            if self._needs_seed_adoption(disk_state, seed):
                assert seed is not None
                new_state = await self._exchange_refresh_token(
                    seed, seed_sha256=sha256_hex(seed)
                )
                self._state = new_state
                self._persist_best_effort(new_state)
                assert new_state.access_token is not None
                return new_state.access_token, new_state.refreshed_at

            if disk_state is not None and disk_state.access_token:
                token_changed = disk_state.access_token != failed_token
                recently_refreshed_by_other = (
                    disk_state.refreshed_at > 0
                    and (now - disk_state.refreshed_at) < self._reactive_dedup_window_secs
                    and (
                        token_changed
                        or (
                            failed_refreshed_at is not None
                            and disk_state.refreshed_at > failed_refreshed_at
                        )
                    )
                )
                fresh_and_changed = token_changed and self._is_access_token_fresh(disk_state, now)
                if recently_refreshed_by_other or fresh_and_changed:
                    self._state = disk_state
                    self._file_sig = self._stat_cache()
                    return disk_state.access_token, disk_state.refreshed_at

            state = disk_state if disk_state is not None else self._state
            if state is None or not state.refresh_token:
                raise AuthExpiredError(
                    "xAI returned HTTP 401 and no refresh token is available. "
                    "Run `x-search-mcp login`."
                )

            new_state = await self._exchange_refresh_token(
                state.refresh_token,
                seed_sha256=state.seed_sha256,
            )
            self._state = new_state
            self._persist_best_effort(new_state)
            assert new_state.access_token is not None
            return new_state.access_token, new_state.refreshed_at

    async def save_tokens(self, state: TokenState) -> None:
        """Persist freshly obtained tokens atomically under cross-process lock."""
        async with self._locked(require_writable=True):
            self._persist_best_effort(state, require_writable=True)
            self._state = state

    async def start_device_flow(self) -> DeviceAuthorization:
        """Initiate RFC 8628 device authorization against ``auth.x.ai``."""
        async with self._http_client() as client:
            endpoints = await self._get_endpoints(client)
            device_url = validate_xai_endpoint(
                endpoints.device_authorization_endpoint,
                label="device_authorization_endpoint",
            )
            try:
                resp = await client.post(
                    device_url,
                    data={
                        "client_id": OAUTH_CLIENT_ID,
                        "scope": OAUTH_SCOPE,
                    },
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    timeout=30.0,
                )
            except httpx.HTTPError as exc:
                raise UpstreamAPIError(
                    f"Failed to start xAI device login flow: {exc}"
                ) from exc

        if resp.status_code != 200:
            detail = _extract_oauth_error(resp)
            raise UpstreamAPIError(
                f"xAI device authorization failed ({resp.status_code}: {detail}).",
                status_code=resp.status_code,
            )

        body = resp.json()
        device_code = body.get("device_code")
        user_code = body.get("user_code")
        verification_uri = body.get("verification_uri")
        verification_uri_complete = body.get("verification_uri_complete")
        if not device_code or not user_code or not verification_uri:
            raise UpstreamAPIError(
                "xAI device authorization response was missing required fields."
            )
        validate_xai_endpoint(
            verification_uri,
            label="verification_uri",
            allowed_domains=_VERIFICATION_URI_DOMAINS,
        )
        if verification_uri_complete is not None:
            validate_xai_endpoint(
                verification_uri_complete,
                label="verification_uri_complete",
                allowed_domains=_VERIFICATION_URI_DOMAINS,
            )
        return DeviceAuthorization(
            device_code=str(device_code),
            user_code=str(user_code),
            verification_uri=str(verification_uri),
            verification_uri_complete=(
                str(verification_uri_complete) if verification_uri_complete else None
            ),
            expires_in=int(body.get("expires_in", 600)),
            interval=max(1, int(body.get("interval", 5))),
        )

    async def poll_device_token(
        self,
        auth: DeviceAuthorization,
        *,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
    ) -> TokenState:
        """Poll the OAuth2 token endpoint until device login succeeds or expires."""
        interval = max(1, auth.interval)
        deadline = self._clock() + max(1, auth.expires_in)

        async with self._http_client() as client:
            endpoints = await self._get_endpoints(client)
            token_url = validate_xai_endpoint(endpoints.token_endpoint, label="token_endpoint")

            while True:
                if self._clock() >= deadline:
                    raise AuthExpiredError(
                        "Device authorization code expired. Run `x-search-mcp login` again."
                    )
                await sleep_fn(interval)
                try:
                    resp = await client.post(
                        token_url,
                        data={
                            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                            "device_code": auth.device_code,
                            "client_id": OAUTH_CLIENT_ID,
                        },
                        headers={"Content-Type": "application/x-www-form-urlencoded"},
                        timeout=30.0,
                    )
                except httpx.HTTPError as exc:
                    raise UpstreamAPIError(
                        f"Network error while polling xAI login status: {exc}"
                    ) from exc

                if resp.status_code == 200:
                    body = resp.json()
                    env_seed = self._get_seed()
                    return _token_state_from_oauth_response(
                        body,
                        now=self._clock(),
                        seed_sha256=sha256_hex(env_seed) if env_seed else None,
                    )

                err_code, err_desc = _extract_oauth_error_pair(resp)
                if err_code == "authorization_pending":
                    continue
                if err_code == "slow_down":
                    interval += 5
                    continue
                if err_code == "access_denied":
                    raise AuthExpiredError("Authorization was denied by the user.")
                if err_code == "expired_token":
                    raise AuthExpiredError(
                        "Device authorization code expired. Run `x-search-mcp login` again."
                    )
                detail = f"{err_code}: {err_desc}" if err_desc else (err_code or resp.text)
                raise UpstreamAPIError(
                    f"Device login failed ({resp.status_code}: {detail}).",
                    status_code=resp.status_code,
                )

    async def revoke_and_clear(self) -> dict[str, Any]:
        """Best-effort token revocation via ``auth.x.ai`` and local cache removal."""
        result: dict[str, Any] = {
            "cache_path": str(self.cache_path),
            "existed": False,
            "revoked_refresh_token": False,
            "revoked_access_token": False,
            "removed": False,
            "warnings": [],
        }

        state: TokenState | None = None
        if self.cache_path.exists():
            result["existed"] = True
            try:
                state = read_token_file(self.cache_path)
            except AuthExpiredError as exc:
                result["warnings"].append(str(exc))

        if state is not None:
            async with self._http_client() as client:
                try:
                    endpoints = await self._get_endpoints(client)
                    revoke_url = validate_xai_endpoint(
                        endpoints.revocation_endpoint, label="revocation_endpoint"
                    )
                except UntrustedEndpointError as exc:
                    result["warnings"].append(str(exc))
                    revoke_url = None

                if revoke_url:
                    for token_val, hint, field in (
                        (state.refresh_token, "refresh_token", "revoked_refresh_token"),
                        (state.access_token, "access_token", "revoked_access_token"),
                    ):
                        if not token_val:
                            continue
                        try:
                            resp = await client.post(
                                revoke_url,
                                data={
                                    "token": token_val,
                                    "token_type_hint": hint,
                                    "client_id": OAUTH_CLIENT_ID,
                                },
                                headers={"Content-Type": "application/x-www-form-urlencoded"},
                                timeout=15.0,
                            )
                            if 200 <= resp.status_code < 300:
                                result[field] = True
                            else:
                                result["warnings"].append(
                                    f"Revoking {hint} returned HTTP {resp.status_code}"
                                )
                        except httpx.HTTPError as exc:
                            result["warnings"].append(f"Revoking {hint} failed: {exc}")

        async with self._locked():
            if self.cache_path.exists():
                self.cache_path.unlink()
                result["removed"] = True
            self._state = None
            self._file_sig = None

        return result

    async def fetch_billing_status(self) -> dict[str, Any]:
        """Fetch unified subscription/credit status via ``cli-chat-proxy.grok.com``."""
        token, refreshed_at = await self.get_access_token_with_meta()
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            **grok_shell_headers(),
        }
        async with self._http_client() as client:
            resp = await client.get(XAI_BILLING_URL, headers=headers, timeout=20.0)
            if resp.status_code == 401:
                token, _ = await self.force_refresh(
                    failed_token=token,
                    failed_refreshed_at=refreshed_at,
                )
                headers["Authorization"] = f"Bearer {token}"
                resp = await client.get(XAI_BILLING_URL, headers=headers, timeout=20.0)

        if resp.status_code == 401:
            raise AuthExpiredError(
                "xAI billing endpoint rejected token (HTTP 401). Run `x-search-mcp login`."
            )
        if resp.status_code != 200:
            raise UpstreamAPIError(
                f"Billing check failed (HTTP {resp.status_code}): {resp.text[:300]}",
                status_code=resp.status_code,
            )
        try:
            parsed = resp.json()
        except ValueError as exc:
            raise UpstreamAPIError("Billing endpoint returned invalid JSON.") from exc
        if not isinstance(parsed, dict):
            return {"raw": parsed}
        return parsed


def _extract_oauth_error_pair(resp: httpx.Response) -> tuple[str | None, str | None]:
    try:
        data = resp.json()
    except ValueError:
        return None, resp.text.strip()[:300] or None
    if isinstance(data, dict):
        err = data.get("error")
        desc = data.get("error_description") or data.get("message")
        return (
            str(err) if err is not None else None,
            str(desc) if desc is not None else None,
        )
    return None, None


def _extract_oauth_error(resp: httpx.Response) -> str:
    err, desc = _extract_oauth_error_pair(resp)
    if err and desc:
        return f"{err} ({desc})"
    if err:
        return err
    if desc:
        return desc
    return resp.text.strip()[:300] or "unknown error"
