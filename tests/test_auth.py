"""Tests for OAuth2 host pinning, token cache lifecycle, flock dedup, and device flow."""

from __future__ import annotations

import asyncio
import json
import stat
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from tests.conftest import make_jwt
from x_search_mcp.auth import (
    TokenManager,
    TokenState,
    discover_oauth_endpoints,
    read_token_file,
    sha256_hex,
    should_open_browser,
    validate_xai_endpoint,
    write_token_file_atomic,
)
from x_search_mcp.errors import AuthExpiredError, UntrustedEndpointError


class TestEndpointHostPinning:
    @pytest.mark.parametrize(
        "url",
        [
            "https://auth.x.ai/oauth2/token",
            "https://x.ai/oauth2/device/code",
            "https://sub.auth.x.ai/oauth2/revoke",
            "https://auth.x.ai:443/oauth2/token",
        ],
    )
    def test_valid_xai_https_endpoints_accepted(self, url: str) -> None:
        assert validate_xai_endpoint(url) == url

    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://auth.x.ai/oauth2/token",  # non-HTTPS
            "https://evil.example/oauth2/token",  # wrong host
            "https://evilx.ai/oauth2/token",  # lookalike suffix
            "https://x.ai.evil.com/oauth2/token",  # prefix hijack
            "https://auth.x.ai@evil.com/oauth2/token",  # userinfo trick
            "https://auth.x.ai:8443/oauth2/token",  # non-443 port
            "https://auth.x.ai:notaport/oauth2/token",  # malformed port
            "",
        ],
    )
    def test_untrusted_endpoints_rejected(self, bad_url: str) -> None:
        with pytest.raises(UntrustedEndpointError):
            validate_xai_endpoint(bad_url)

    async def test_discovery_rejects_spoofed_endpoint_before_sending_tokens(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": now - 10}),
                refresh_token="rt_secret",
                expires_at=now - 10,
            ),
        )
        posted_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                posted_urls.append(str(request.url))
            return httpx.Response(
                200,
                json={"token_endpoint": "https://attacker.example/steal"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            with pytest.raises(UntrustedEndpointError):
                await tm.get_access_token()

        assert posted_urls == []

    async def test_discovery_falls_back_when_unavailable(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(503)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            endpoints = await discover_oauth_endpoints(http_client)

        assert endpoints.device_authorization_endpoint == "https://auth.x.ai/oauth2/device/code"
        assert endpoints.token_endpoint == "https://auth.x.ai/oauth2/token"
        assert endpoints.revocation_endpoint == "https://auth.x.ai/oauth2/revoke"


class TestTokenCacheLifecycle:
    def test_atomic_write_sets_0600_and_leaves_no_tmp_files(self, tmp_path: Path) -> None:
        cache = tmp_path / "nested" / "tokens.json"
        state = TokenState(
            access_token="at_1",
            refresh_token="rt_1",
            expires_at=int(time.time()) + 3600,
            refreshed_at=time.time(),
        )
        write_token_file_atomic(cache, state)

        mode = stat.S_IMODE(cache.stat().st_mode)
        assert mode == 0o600
        assert [p.name for p in cache.parent.iterdir()] == ["tokens.json"]
        loaded = read_token_file(cache)
        assert loaded is not None
        assert loaded.access_token == "at_1"
        assert loaded.refresh_token == "rt_1"

    async def test_seed_bootstrap_persists_rotation_and_reseeds_on_hash_change(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        exchanges: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            form = dict(
                pair.split("=", 1) for pair in request.content.decode("utf-8").split("&")
            )
            rt = form["refresh_token"]
            exchanges.append(rt)
            return httpx.Response(
                200,
                json={
                    "access_token": make_jwt({"exp": now + 3600, "from": rt}),
                    "refresh_token": f"rotated_{rt}",
                    "expires_in": 3600,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            # 1. Cache missing -> adopts seed_v1
            tm1 = TokenManager(
                cache_path=cache, refresh_token_seed="seed_v1", http_client=http_client
            )
            tok1 = await tm1.get_access_token()
            assert exchanges == ["seed_v1"]

            saved = read_token_file(cache)
            assert saved is not None
            assert saved.seed_sha256 == sha256_hex("seed_v1")
            assert saved.refresh_token == "rotated_seed_v1"

            # 2. Same seed on a new process -> reuses cached token without hitting network
            tm2 = TokenManager(
                cache_path=cache, refresh_token_seed="seed_v1", http_client=http_client
            )
            tok2 = await tm2.get_access_token()
            assert tok2 == tok1
            assert exchanges == ["seed_v1"]

            # 3. Seed changes to seed_v2 -> SHA-256 differs -> re-seeds and persists new rotation
            tm3 = TokenManager(
                cache_path=cache, refresh_token_seed="seed_v2", http_client=http_client
            )
            tok3 = await tm3.get_access_token()
            assert tok3 != tok1
            assert exchanges == ["seed_v1", "seed_v2"]
            saved2 = read_token_file(cache)
            assert saved2 is not None
            assert saved2.seed_sha256 == sha256_hex("seed_v2")
            assert saved2.refresh_token == "rotated_seed_v2"

    async def test_hot_reload_on_external_file_update(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        tok_a = make_jwt({"exp": now + 3600, "session": "a"})
        tok_b = make_jwt({"exp": now + 7200, "session": "b"})

        write_token_file_atomic(
            cache, TokenState(access_token=tok_a, refresh_token="rt_a", expires_at=now + 3600)
        )

        tm = TokenManager(cache_path=cache, refresh_token_seed=None)
        assert await tm.get_access_token() == tok_a

        # Simulate external `kubectl exec ... x-search-mcp login` atomically replacing tokens.json
        write_token_file_atomic(
            cache, TokenState(access_token=tok_b, refresh_token="rt_b", expires_at=now + 7200)
        )
        assert await tm.get_access_token() == tok_b

    async def test_proactive_refresh_within_120s_leeway(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        expiring_jwt = make_jwt({"exp": int(now) + 90})  # < 120s leeway
        refreshed_jwt = make_jwt({"exp": int(now) + 3600})
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=expiring_jwt,
                refresh_token="rt_1",
                expires_at=int(now) + 90,
                refreshed_at=now - 3500,
            ),
        )

        token_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal token_calls
            if str(request.url).endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            token_calls += 1
            return httpx.Response(
                200,
                json={"access_token": refreshed_jwt, "refresh_token": "rt_2", "expires_in": 3600},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now,
            )
            got = await tm.get_access_token()

        assert got == refreshed_jwt
        assert token_calls == 1

    async def test_concurrent_refresh_dedup_across_managers_and_401_window(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        stale_jwt = make_jwt({"exp": int(now) + 30})
        fresh_jwt = make_jwt({"exp": int(now) + 3600})
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=stale_jwt,
                refresh_token="rt_1",
                expires_at=int(now) + 30,
                refreshed_at=now - 1000,
            ),
        )

        refresh_count = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal refresh_count
            if str(request.url).endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            refresh_count += 1
            await asyncio.sleep(0.05)
            return httpx.Response(
                200,
                json={"access_token": fresh_jwt, "refresh_token": "rt_2", "expires_in": 3600},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            # Two independent TokenManager instances sharing tokens.json + tokens.json.lock
            tm1 = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now,
            )
            tm2 = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now,
            )
            r1, r2 = await asyncio.gather(tm1.get_access_token(), tm2.get_access_token())
            assert r1 == fresh_jwt
            assert r2 == fresh_jwt
            assert refresh_count == 1

            # Reactive 401 on stale_jwt after another process refreshed 5s ago skips refresh
            tm3 = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now + 5.0,
            )
            tok_after, _ = await tm3.force_refresh(failed_token=stale_jwt)
            assert tok_after == fresh_jwt
            assert refresh_count == 1

    async def test_cross_process_flock_blocks_until_holder_releases(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        lock_file = Path(f"{cache}.lock")
        now = int(time.time())
        stale_jwt = make_jwt({"exp": now + 10})
        refreshed_by_peer = make_jwt({"exp": now + 3600, "from": "peer_process"})
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=stale_jwt,
                refresh_token="rt_1",
                expires_at=now + 10,
                refreshed_at=float(now - 500),
            ),
        )

        # Spawn a real child process that acquires flock, holds it briefly, writes fresh tokens,
        # and releases flock. Our TokenManager must wait on flock and adopt the peer's token
        # with ZERO HTTP refresh calls.
        peer_script = (
            "import fcntl, os, sys, time; "
            "from pathlib import Path; "
            "from x_search_mcp.auth import TokenState, write_token_file_atomic; "
            "cache, lock, tok, exp = "
            "Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]); "
            "fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600); "
            "fcntl.flock(fd, fcntl.LOCK_EX); "
            "print('LOCKED', flush=True); "
            "time.sleep(0.25); "
            "state = TokenState("
            "access_token=tok, refresh_token='rt_peer', expires_at=exp, refreshed_at=time.time()); "
            "write_token_file_atomic(cache, state); "
            "fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd)"
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                peer_script,
                str(cache),
                str(lock_file),
                refreshed_by_peer,
                str(now + 3600),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            ready = proc.stdout.readline().strip()
            assert ready == "LOCKED"

            http_calls = 0

            def handler(_request: httpx.Request) -> httpx.Response:
                nonlocal http_calls
                http_calls += 1
                raise AssertionError("Should not call OAuth token endpoint after peer refreshed")

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
                tm = TokenManager(
                    cache_path=cache, refresh_token_seed=None, http_client=http_client
                )
                got = await tm.get_access_token()

            assert got == refreshed_by_peer
            assert http_calls == 0
        finally:
            proc.wait(timeout=5)
            assert proc.returncode == 0


class TestDeviceFlowAndLogout:
    async def test_device_flow_handles_pending_slow_down_and_success(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        poll_attempt = 0
        slept: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal poll_attempt
            url = str(request.url)
            if url.endswith("/.well-known/openid-configuration"):
                return httpx.Response(
                    200,
                    json={
                        "device_authorization_endpoint": "https://auth.x.ai/oauth2/device/code",
                        "token_endpoint": "https://auth.x.ai/oauth2/token",
                        "revocation_endpoint": "https://auth.x.ai/oauth2/revoke",
                    },
                )
            if url == "https://auth.x.ai/oauth2/device/code":
                return httpx.Response(
                    200,
                    json={
                        "device_code": "dev_123",
                        "user_code": "ABCD-EFGH",
                        "verification_uri": "https://auth.x.ai/device",
                        "verification_uri_complete": "https://auth.x.ai/device?user_code=ABCD-EFGH",
                        "expires_in": 600,
                        "interval": 2,
                    },
                )
            if url == "https://auth.x.ai/oauth2/token":
                poll_attempt += 1
                if poll_attempt == 1:
                    return httpx.Response(400, json={"error": "authorization_pending"})
                if poll_attempt == 2:
                    return httpx.Response(400, json={"error": "slow_down"})
                return httpx.Response(
                    200,
                    json={
                        "access_token": make_jwt({"exp": int(now) + 3600}),
                        "refresh_token": "rt_device",
                        "expires_in": 3600,
                    },
                )
            raise AssertionError(f"Unexpected URL: {url}")

        async def fake_sleep(secs: float) -> None:
            slept.append(secs)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now,
            )
            device = await tm.start_device_flow()
            assert device.user_code == "ABCD-EFGH"
            state = await tm.poll_device_token(device, sleep_fn=fake_sleep)
            await tm.save_tokens(state)

        assert slept == [2, 2, 7]
        assert state.refresh_token == "rt_device"
        assert cache.exists()
        assert json.loads(cache.read_text(encoding="utf-8"))["refresh_token"] == "rt_device"

    async def test_revoke_and_clear_best_effort(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        write_token_file_atomic(
            cache,
            TokenState(
                access_token="at_bye",
                refresh_token="rt_bye",
                expires_at=int(time.time()) + 3600,
            ),
        )
        revoked_hints: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            if url == "https://auth.x.ai/oauth2/revoke":
                form = dict(
                    pair.split("=", 1) for pair in request.content.decode("utf-8").split("&")
                )
                revoked_hints.append(form["token_type_hint"])
                return httpx.Response(200)
            raise AssertionError(f"Unexpected URL: {url}")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            res = await tm.revoke_and_clear()

        assert revoked_hints == ["refresh_token", "access_token"]
        assert res["removed"] is True
        assert not cache.exists()

    def test_should_open_browser_skips_ssh_and_k8s(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SSH_CONNECTION", raising=False)
        monkeypatch.delenv("SSH_CLIENT", raising=False)
        monkeypatch.delenv("SSH_TTY", raising=False)
        monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
        assert should_open_browser(no_open=True) is False

        monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 1234 5.6.7.8 22")
        assert should_open_browser(no_open=False) is False

        monkeypatch.delenv("SSH_CONNECTION")
        monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.96.0.1")
        assert should_open_browser(no_open=False) is False

    async def test_corrupted_token_cache_raises_auth_expired(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        cache.write_text("{not valid json", encoding="utf-8")
        tm = TokenManager(cache_path=cache, refresh_token_seed=None)
        with pytest.raises(AuthExpiredError, match=r"^AUTH_EXPIRED:.*corrupted"):
            await tm.get_access_token()

    async def test_non_utf8_token_cache_raises_auth_expired(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        cache.write_bytes(b"\xff\xfe\x00\x80")
        tm = TokenManager(cache_path=cache, refresh_token_seed=None)
        with pytest.raises(AuthExpiredError, match=r"^AUTH_EXPIRED:.*UnicodeDecodeError"):
            await tm.get_access_token()

    async def test_device_polling_retries_transient_errors_and_5xx(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        attempt = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempt
            url = str(request.url)
            if url.endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            if url == "https://auth.x.ai/oauth2/device/code":
                return httpx.Response(
                    200,
                    json={
                        "device_code": "dev_retry",
                        "user_code": "WXYZ-1234",
                        "verification_uri": "https://auth.x.ai/device",
                        "expires_in": 600,
                        "interval": 1,
                    },
                )
            attempt += 1
            if attempt == 1:
                raise httpx.ConnectError("temporary dns hiccup")
            if attempt == 2:
                return httpx.Response(503, text="service unavailable")
            return httpx.Response(
                200,
                json={
                    "access_token": make_jwt({"exp": int(now) + 3600}),
                    "refresh_token": "rt_recovered",
                    "expires_in": 3600,
                },
            )

        async def fast_sleep(_secs: float) -> None:
            return None

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now,
            )
            device = await tm.start_device_flow()
            state = await tm.poll_device_token(device, sleep_fn=fast_sleep)

        assert attempt == 3
        assert state.refresh_token == "rt_recovered"


class TestSingleUseRefreshEdgeCases:
    async def test_cancelled_caller_does_not_lose_rotated_refresh_token(
        self, tmp_path: Path
    ) -> None:
        """M1: caller cancellation mid-refresh must still persist the rotated token."""
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": int(now) + 10, "gen": 0}),
                refresh_token="rt_0",
                expires_at=int(now) + 10,
                refreshed_at=now - 3600,
            ),
        )

        # Single-use rotating OAuth server: each refresh_token can only be used once.
        valid_rt = "rt_0"
        gen = 0
        exchange_started = asyncio.Event()
        release_response = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal valid_rt, gen
            if str(request.url).endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            form = dict(
                pair.split("=", 1) for pair in request.content.decode("utf-8").split("&")
            )
            if form["refresh_token"] != valid_rt:
                return httpx.Response(400, json={"error": "invalid_grant"})
            # Consume old token immediately before network response finishes.
            gen += 1
            valid_rt = f"rt_{gen}"
            exchange_started.set()
            await release_response.wait()
            return httpx.Response(
                200,
                json={
                    "access_token": make_jwt({"exp": int(now) + 3600, "gen": gen}),
                    "refresh_token": valid_rt,
                    "expires_in": 3600,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now,
            )
            task = asyncio.create_task(tm.get_access_token())
            await exchange_started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # Let the shielded exchange finish and drain on shutdown.
            release_response.set()
            await tm.aclose()

            # Rotated token must be persisted on disk and usable by a fresh TokenManager.
            saved = read_token_file(cache)
            assert saved is not None
            assert saved.refresh_token == "rt_1"

            tm2 = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now + 3550,  # trigger next proactive rotation
            )
            next_tok = await tm2.get_access_token()
            assert next_tok
            saved2 = read_token_file(cache)
            assert saved2 is not None
            assert saved2.refresh_token == "rt_2"

    async def test_unwritable_cache_preserves_rotated_tokens_across_expiry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """M3: when disk writes fail, memory stays ahead of stale disk and seed."""
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        current_time = now
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": int(now) + 10, "gen": 0}),
                refresh_token="rt_0",
                expires_at=int(now) + 10,
                refreshed_at=now - 3600,
            ),
        )

        # Simulate a read-only filesystem on every write attempt.
        def fail_write(_path: Path, _state: TokenState) -> None:
            raise PermissionError("read-only filesystem")

        monkeypatch.setattr("x_search_mcp.auth.write_token_file_atomic", fail_write)

        valid_rt = "rt_0"
        gen = 0
        seen_rts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal valid_rt, gen
            if str(request.url).endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            form = dict(
                pair.split("=", 1) for pair in request.content.decode("utf-8").split("&")
            )
            rt = form["refresh_token"]
            seen_rts.append(rt)
            if rt != valid_rt:
                return httpx.Response(400, json={"error": "invalid_grant"})
            gen += 1
            valid_rt = f"rt_{gen}"
            return httpx.Response(
                200,
                json={
                    "access_token": make_jwt({"exp": int(current_time) + 600, "gen": gen}),
                    "refresh_token": valid_rt,
                    "expires_in": 600,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: current_time,
            )
            tok1 = await tm.get_access_token()
            assert tok1

            # Advance past expiry -> must rotate from in-memory rt_1, NOT stale disk rt_0.
            current_time += 700
            tok2 = await tm.get_access_token()
            assert tok2 != tok1
            assert seen_rts == ["rt_0", "rt_1"]

    async def test_unwritable_cache_with_seed_does_not_replay_seed_on_expiry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache = tmp_path / "missing" / "tokens.json"
        current_time = 1_800_000_000.0

        def fail_write(_path: Path, _state: TokenState) -> None:
            raise PermissionError("read-only filesystem")

        monkeypatch.setattr("x_search_mcp.auth.write_token_file_atomic", fail_write)

        valid_rt = "seed_once"
        seen_rts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal valid_rt
            if str(request.url).endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            form = dict(
                pair.split("=", 1) for pair in request.content.decode("utf-8").split("&")
            )
            rt = form["refresh_token"]
            seen_rts.append(rt)
            if rt != valid_rt:
                return httpx.Response(400, json={"error": "invalid_grant"})
            valid_rt = f"rotated_from_{rt}"
            return httpx.Response(
                200,
                json={
                    "access_token": make_jwt({"exp": int(current_time) + 600, "rt": valid_rt}),
                    "refresh_token": valid_rt,
                    "expires_in": 600,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed="seed_once",
                http_client=http_client,
                clock=lambda: current_time,
            )
            await tm.get_access_token()
            current_time += 700
            await tm.get_access_token()

        assert seen_rts == ["seed_once", "rotated_from_seed_once"]

    async def test_stale_seed_falls_back_to_valid_cached_login_and_is_not_retried(
        self, tmp_path: Path
    ) -> None:
        """M4: a dead seed must not block a valid login cache, and shouldn't retry each call."""
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        good_jwt = make_jwt({"exp": int(now) + 3600, "user": "logged_in"})
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=good_jwt,
                refresh_token="rt_good",
                expires_at=int(now) + 3600,
                refreshed_at=now,
            ),
        )

        token_requests: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url).endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            form = dict(
                pair.split("=", 1) for pair in request.content.decode("utf-8").split("&")
            )
            token_requests.append(form["refresh_token"])
            return httpx.Response(400, json={"error": "invalid_grant"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed="dead_seed",
                http_client=http_client,
                clock=lambda: now,
            )
            assert await tm.get_access_token() == good_jwt
            # Second call should NOT retry the dead seed.
            assert await tm.get_access_token() == good_jwt

        assert token_requests == ["dead_seed"]

    async def test_proactive_refresh_5xx_keeps_still_valid_token(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        valid_jwt = make_jwt({"exp": int(now) + 90})  # within 120s leeway, still valid 90s
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=valid_jwt,
                refresh_token="rt_1",
                expires_at=int(now) + 90,
                refreshed_at=now - 3500,
            ),
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url).endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            return httpx.Response(503, text="temporarily unavailable")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now,
            )
            assert await tm.get_access_token() == valid_jwt

    async def test_persistent_401_does_not_keep_rotating_within_dedup_window(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        tok_0 = make_jwt({"exp": int(now) + 3600, "gen": 0})
        tok_1 = make_jwt({"exp": int(now) + 3600, "gen": 1})
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=tok_0,
                refresh_token="rt_0",
                expires_at=int(now) + 3600,
                refreshed_at=now - 60,
            ),
        )

        refreshes = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal refreshes
            if str(request.url).endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            refreshes += 1
            return httpx.Response(
                200,
                json={
                    "access_token": tok_1,
                    "refresh_token": f"rt_{refreshes}",
                    "expires_in": 3600,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(
                cache_path=cache,
                refresh_token_seed=None,
                http_client=http_client,
                clock=lambda: now,
            )
            # First 401 refreshes tok_0 -> tok_1.
            new_tok, _ = await tm.force_refresh(failed_token=tok_0)
            assert new_tok == tok_1
            assert refreshes == 1

            # Immediate 401 on tok_1 within 20s raises AuthExpiredError without rotating again.
            with pytest.raises(AuthExpiredError, match="repeatedly rejected"):
                await tm.force_refresh(failed_token=tok_1)
            assert refreshes == 1

    async def test_force_refresh_does_not_resurrect_deleted_cache(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        now = 1_800_000_000.0
        tok_0 = make_jwt({"exp": int(now) + 3600})
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=tok_0,
                refresh_token="rt_0",
                expires_at=int(now) + 3600,
                refreshed_at=now,
            ),
        )
        tm = TokenManager(cache_path=cache, refresh_token_seed=None, clock=lambda: now)
        assert await tm.get_access_token() == tok_0

        # Simulate external `x-search-mcp logout` deleting tokens.json
        cache.unlink()
        with pytest.raises(AuthExpiredError):
            await tm.force_refresh(failed_token=tok_0)
        assert not cache.exists()
