"""Tests for the unified x-search-mcp CLI subcommands."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest

from tests.conftest import make_jwt, sample_responses_payload
from x_search_mcp import cli
from x_search_mcp.auth import (
    DeviceAuthorization,
    TokenManager,
    TokenState,
    read_token_file,
    write_token_file_atomic,
)


class TestStatusCLI:
    def test_status_offline_missing_token_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.delenv("XAI_REFRESH_TOKEN_SEED", raising=False)
        cache = tmp_path / "missing.json"
        rc = cli.main(["status", "--offline", "--token-file", str(cache)])
        assert rc == 1
        out = capsys.readouterr().out
        assert "not logged in" in out

    def test_status_offline_with_valid_jwt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.delenv("XAI_REFRESH_TOKEN_SEED", raising=False)
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        jwt_tok = make_jwt({"sub": "user_42", "email": "dev@example.com", "exp": now + 1800})
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=jwt_tok,
                refresh_token="rt_secret_never_printed",
                expires_at=now + 1800,
                refreshed_at=float(now),
            ),
        )

        rc = cli.main(["status", "--offline", "--json", "--token-file", str(cache)])
        assert rc == 0
        raw_out = capsys.readouterr().out
        assert "rt_secret_never_printed" not in raw_out
        assert jwt_tok not in raw_out
        data = json.loads(raw_out)
        assert data["token_file_exists"] is True
        assert data["token_file_mode"] == "0600"
        assert data["access_token_valid"] is True
        assert data["email"] == "dev@example.com"
        assert data["billing"] is None

    async def test_billing_fetch_uses_grok_shell_headers_and_summarizes(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        jwt_tok = make_jwt({"exp": now + 3600})
        write_token_file_atomic(
            cache,
            TokenState(access_token=jwt_tok, refresh_token="rt_1", expires_at=now + 3600),
        )

        seen_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            assert str(request.url) == "https://cli-chat-proxy.grok.com/v1/billing?format=credits"
            seen_headers.update(dict(request.headers))
            return httpx.Response(
                200,
                json={
                    "accountStatus": "ACTIVE",
                    "creditUsagePercent": 18.5,
                    "resetAt": "2026-05-10T00:00:00Z",
                    "products": [
                        {"product": "x_search", "creditUsagePercent": 12.0},
                        {"product": "grok_cli", "creditUsagePercent": 6.5},
                    ],
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            raw = await tm.fetch_billing_status()

        assert seen_headers["x-grok-client-identifier"] == "grok-shell"
        assert seen_headers["x-grok-client-version"] == "1.0.100"
        assert seen_headers["x-xai-token-auth"] == "xai-grok-cli"
        summary = cli._summarize_billing(raw)
        assert summary["account_status"] == "ACTIVE"
        assert summary["credit_usage_percent"] == 18.5
        assert summary["reset_at"] == "2026-05-10T00:00:00Z"
        assert len(summary["products"]) == 2

    def test_status_degrades_gracefully_when_billing_offline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.delenv("XAI_REFRESH_TOKEN_SEED", raising=False)
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"sub": "u1", "exp": now + 1800}),
                refresh_token="rt_1",
                expires_at=now + 1800,
                refreshed_at=float(now),
            ),
        )

        async def fail_billing(self) -> dict[str, object]:
            raise httpx.ConnectError("network unreachable")

        monkeypatch.setattr(cli.TokenManager, "fetch_billing_status", fail_billing)
        rc = cli.main(["status", "--token-file", str(cache)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "File present: yes" in out
        assert "Live billing check skipped/failed" in out

    def test_status_reflects_refreshed_cache_after_live_billing_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.delenv("XAI_REFRESH_TOKEN_SEED", raising=False)
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": now - 600}),
                refresh_token="rt_old",
                expires_at=now - 600,
                refreshed_at=float(now - 3600),
            ),
        )

        async def fake_billing(self) -> dict[str, object]:
            # Simulate proactive refresh updating cache during billing call
            write_token_file_atomic(
                self.cache_path,
                TokenState(
                    access_token=make_jwt({"email": "fresh@example.com", "exp": now + 3600}),
                    refresh_token="rt_new",
                    expires_at=now + 3600,
                    refreshed_at=float(now),
                ),
            )
            return {"accountStatus": "ACTIVE", "creditUsagePercent": 5.0}

        monkeypatch.setattr(cli.TokenManager, "fetch_billing_status", fake_billing)
        rc = cli.main(["status", "--json", "--token-file", str(cache)])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["access_token_valid"] is True
        assert data["email"] == "fresh@example.com"
        assert data["billing"]["account_status"] == "ACTIVE"


class TestSearchCLI:
    def test_search_cli_json_and_text_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": now + 3600}),
                refresh_token="rt_1",
                expires_at=now + 3600,
            ),
        )

        seen_sorts: list[str] = []

        async def fake_x_search(self, **kwargs):  # type: ignore[no-untyped-def]
            assert kwargs["query"] == "fastmcp 4"
            assert kwargs["depth"] == "quick"
            seen_sorts.append(kwargs["sort"])
            assert kwargs["allowed_x_handles"] == ["@alice", "@bob"]
            assert kwargs["from_date"] == "2026-05-01"
            assert kwargs["to_date"] == "2026-05-02"
            assert kwargs["enable_image_understanding"] is True
            assert kwargs["enable_video_understanding"] is False
            return {
                "answer": "FastMCP 4 shipped.",
                "citations": ["https://x.com/alice/status/111"],
                "tool_calls": [{"name": "x_keyword_search"}],
                "model": "grok-4.5",
                "degraded": True,
                "warnings": ["partial_rate_limit: 1 of 2 internal X search sub-queries failed."],
                "date_window_utc": {
                    "from": "2026-05-01",
                    "to_inclusive": "2026-05-02",
                    "to_exclusive_sent": "2026-05-03",
                },
                "usage": {
                    "x_search_calls": 1,
                    "x_posts_fetched": 2,
                    "x_users_fetched": 0,
                    "input_tokens": 100,
                    "cached_tokens": 0,
                    "output_tokens": 20,
                    "reasoning_tokens": 10,
                    "cost_usd_equiv": 0.000123,
                },
            }

        monkeypatch.setattr(cli.XAIResponsesClient, "x_search", fake_x_search)

        rc_json = cli.main(
            [
                "search",
                "fastmcp 4",
                "--depth",
                "quick",
                "--sort",
                "top",
                "--from",
                "2026-05-01",
                "--to",
                "2026-05-02",
                "--allow",
                "@alice",
                "@bob",
                "--images",
                "--json",
                "--token-file",
                str(cache),
            ]
        )
        assert rc_json == 0
        parsed = json.loads(capsys.readouterr().out)
        assert parsed["answer"] == "FastMCP 4 shipped."

        rc_text = cli.main(
            [
                "search",
                "fastmcp 4",
                "--depth",
                "quick",
                "--from",
                "2026-05-01",
                "--to",
                "2026-05-02",
                "--allow",
                "@alice",
                "--allow",
                "@bob",
                "--images",
                "--token-file",
                str(cache),
            ]
        )
        assert rc_text == 0
        assert seen_sorts == ["top", "mixed"]
        out = capsys.readouterr().out
        assert "FastMCP 4 shipped." in out
        assert "https://x.com/alice/status/111" in out
        assert "Warnings:" in out
        assert "partial_rate_limit:" in out
        assert "cost_usd_equiv=$0.000123" in out

    def test_logout_cli_missing_cache(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cache = tmp_path / "missing.json"
        rc = cli.main(["logout", "--token-file", str(cache)])
        assert rc == 0
        assert "No token cache found" in capsys.readouterr().out

    def test_logout_cli_removes_existing_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cache = tmp_path / "tokens.json"
        write_token_file_atomic(
            cache,
            TokenState(access_token="at_1", refresh_token="rt_1", expires_at=int(time.time()) + 60),
        )

        async def fake_revoke(self) -> dict[str, object]:
            self.cache_path.unlink(missing_ok=True)
            return {
                "cache_path": str(self.cache_path),
                "existed": True,
                "revoked_refresh_token": True,
                "revoked_access_token": True,
                "removed": True,
                "warnings": [],
            }

        monkeypatch.setattr(cli.TokenManager, "revoke_and_clear", fake_revoke)
        rc = cli.main(["logout", "--token-file", str(cache)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "Revoked xAI OAuth token(s)." in out
        assert "Removed local token cache" in out

    def test_login_cli_writes_cache_and_print_seed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())

        async def fake_start(self) -> DeviceAuthorization:
            return DeviceAuthorization(
                device_code="dc_1",
                user_code="ABCD-1234",
                verification_uri="https://auth.x.ai/device",
                verification_uri_complete="https://auth.x.ai/device?user_code=ABCD-1234",
                expires_in=600,
                interval=1,
            )

        async def fake_poll(self, _auth: DeviceAuthorization) -> TokenState:
            return TokenState(
                access_token=make_jwt({"exp": now + 3600}),
                refresh_token="rt_fresh_seed",
                expires_at=now + 3600,
                refreshed_at=float(now),
            )

        monkeypatch.setattr(cli.TokenManager, "start_device_flow", fake_start)
        monkeypatch.setattr(cli.TokenManager, "poll_device_token", fake_poll)

        rc_seed = cli.main(["login", "--no-open", "--print-seed", "--token-file", str(cache)])
        assert rc_seed == 0
        captured = capsys.readouterr()
        assert captured.out.strip() == "rt_fresh_seed"
        assert "ABCD-1234" in captured.err
        assert not cache.exists()

        rc_save = cli.main(["login", "--no-open", "--token-file", str(cache)])
        assert rc_save == 0
        saved = read_token_file(cache)
        assert saved is not None
        assert saved.refresh_token == "rt_fresh_seed"

    def test_login_cli_fails_fast_when_cache_unwritable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cache = tmp_path / "tokens.json"

        def fail_writable(self) -> None:
            raise PermissionError("read-only dir")

        def fail_if_called(self) -> DeviceAuthorization:
            raise AssertionError("start_device_flow should not run when cache is unwritable")

        monkeypatch.setattr(cli.TokenManager, "verify_cache_writable", fail_writable)
        monkeypatch.setattr(cli.TokenManager, "start_device_flow", fail_if_called)

        rc = cli.main(["login", "--no-open", "--token-file", str(cache)])
        assert rc == 1
        assert "not writable" in capsys.readouterr().err

    def test_config_error_exits_cleanly_without_traceback(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setenv("XAI_BACKEND", "bogus")
        rc = cli.main(["serve", "--transport", "stdio"])
        assert rc == 1
        assert "Unsupported XAI_BACKEND" in capsys.readouterr().err

    def test_sample_payload_helper_is_valid(self) -> None:
        assert sample_responses_payload()["model"] == "grok-4.3"
