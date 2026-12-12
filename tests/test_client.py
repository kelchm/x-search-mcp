"""Tests for xAI Responses API client, payload building, parsing, and HTTP error handling."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import make_jwt, sample_responses_payload
from x_search_mcp.auth import TokenManager, TokenState, write_token_file_atomic
from x_search_mcp.client import (
    READ_THREAD_INSTRUCTIONS,
    SYSTEM_INSTRUCTIONS,
    XAIResponsesClient,
    parse_responses_payload,
)
from x_search_mcp.errors import (
    AuthExpiredError,
    EntitlementError,
    RateLimitError,
    UpstreamAPIError,
)
from x_search_mcp.validation import validate_date_range


def _write_fresh_tokens(cache_path: Path, *, access_token: str | None = None) -> str:
    now = int(time.time())
    tok = access_token or make_jwt({"sub": "u1", "exp": now + 3600})
    write_token_file_atomic(
        cache_path,
        TokenState(
            access_token=tok,
            refresh_token="rt_initial",
            expires_at=now + 3600,
            refreshed_at=float(now - 60),
        ),
    )
    return tok


class TestResponseParser:
    def test_extracts_answer_deduped_citations_tool_calls_and_usage(self) -> None:
        payload = sample_responses_payload()
        window = validate_date_range("2026-05-01", "2026-05-03")
        parsed = parse_responses_payload(payload, resolved_model="grok-4.3", date_window=window)

        assert parsed["answer"] == (
            "Firsthand update from @alice (2026-05-01 14:00 UTC). Follow-up confirmed by @bob."
        )
        assert parsed["citations"] == [
            "https://x.com/alice/status/111",
            "https://x.com/bob/status/222",
            "https://x.com/carol/status/333",
            "https://x.com/dave/status/444",
        ]
        assert parsed["tool_calls"] == [
            {"name": "x_keyword_search", "arguments": '{"query": "fastmcp release"}'},
            {"name": "x_user_search", "arguments": '{"query": "fastmcp"}'},
            {"name": "x_thread_fetch"},
        ]
        assert parsed["model"] == "grok-4.3"
        assert parsed["date_window_utc"] == {
            "from": "2026-05-01",
            "to_inclusive": "2026-05-03",
            "to_exclusive_sent": "2026-05-04",
        }
        assert parsed["usage"] == {
            "x_search_calls": 3,
            "x_posts_fetched": 9,
            "x_users_fetched": 1,
            "input_tokens": 1200,
            "cached_tokens": 350,
            "output_tokens": 420,
            "reasoning_tokens": 180,
            "cost_usd_equiv": 0.001235,
        }

    def test_untruncated_long_answer_and_missing_usage(self) -> None:
        long_text = "x" * 25000
        parsed = parse_responses_payload(
            {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": long_text}],
                    }
                ]
            },
            resolved_model="grok-4.7",
        )
        assert len(parsed["answer"]) == 25000
        assert parsed["model"] == "grok-4.7"
        assert "date_window_utc" not in parsed
        assert parsed["usage"]["cost_usd_equiv"] is None
        assert parsed["usage"]["x_search_calls"] == 0
        assert parsed["usage"]["x_posts_fetched"] is None
        assert parsed["usage"]["x_users_fetched"] is None

    def test_custom_tool_call_falls_back_to_arguments_and_unknown_post_counts_stay_none(
        self,
    ) -> None:
        parsed = parse_responses_payload(
            {
                "output": [
                    {
                        "type": "custom_tool_call",
                        "name": "x_thread_fetch",
                        "arguments": '{"post_id": "123"}',
                    }
                ],
                "usage": {"num_sources_used": 7},
            },
            resolved_model="grok-4.3",
        )
        assert parsed["tool_calls"] == [
            {"name": "x_thread_fetch", "arguments": '{"post_id": "123"}'}
        ]
        assert parsed["usage"]["x_search_calls"] == 1
        assert parsed["usage"]["x_posts_fetched"] is None
        assert parsed["usage"]["x_users_fetched"] is None

    def test_incomplete_and_error_response_payloads(self) -> None:
        inc = parse_responses_payload(
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
            resolved_model="grok-4.3",
        )
        assert inc["status"] == "incomplete"
        assert inc["incomplete_details"] == {"reason": "max_output_tokens"}

        with pytest.raises(UpstreamAPIError, match="backend overloaded"):
            parse_responses_payload(
                {"error": {"message": "backend overloaded"}},
                resolved_model="grok-4.3",
            )

    def test_citation_canonicalization_precedence_conflicts_and_boundaries(self) -> None:
        parsed = parse_responses_payload(
            {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": (
                                    "See https://X.com/bob/status/222/photo/1 and "
                                    "[[1]](https://x.com/windowsdev/status/555) quoting "
                                    "'https://x.com/spoof/status/555'. "
                                    "Conflicting prose https://x.com/foo/status/333 vs "
                                    "https://x.com/bar/status/333. "
                                    "Embedded https://evil.com/?u=https://x.com/evil/status/666 "
                                    "and https://evil.com/#https://x.com/evil/status/666. "
                                    "Prose tiebreak attempt https://x.com/tiebreak/status/777."
                                ),
                                "annotations": [
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/i/status/111",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://twitter.com/Alice/status/111?s=20",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://mobile.x.com/alice/statuses/111",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/i/web/status/222",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/i/status/333",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/i/status/444",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/photo_author/status/444/photo/1",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/i/status/555",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/i/status/666",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/i/status/777",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/Alpha/status/777",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/alpha/status/777",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://x.com/Beta/status/777",
                                    },
                                    {
                                        "type": "url_citation",
                                        "url": "https://example.com/system-card",
                                    },
                                ],
                            }
                        ],
                    }
                ],
                "citations": ["https://x.com/i/status/999"],
            },
            resolved_model="grok-4.3",
            fallback_handles_by_id={
                "111": "wrong_input_handle",
                "555": "wrong_input_handle",
                "777": "wrong_input_handle",
                "999": "kuroqnt",
            },
        )
        assert parsed["citations"] == [
            "https://x.com/Alice/status/111",
            "https://x.com/bob/status/222",
            "https://x.com/i/status/333",
            "https://x.com/photo_author/status/444",
            "https://x.com/photo_author/status/444/photo/1",
            "https://x.com/windowsdev/status/555",
            "https://x.com/i/status/666",
            "https://x.com/i/status/777",
            "https://x.com/Alpha/status/777",
            "https://x.com/Beta/status/777",
            "https://example.com/system-card",
            "https://x.com/kuroqnt/status/999",
        ]


class TestXAIResponsesClient:
    async def test_x_search_request_body_api_backend(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        tok = _write_fresh_tokens(cache)
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(
                query="fastmcp release",
                depth="deep",
                allowed_x_handles=["@PrefectIO", "jlowin"],
                from_date="2026-05-01",
                to_date="2026-05-02",
                enable_image_understanding=True,
                enable_video_understanding=True,
                max_turns=8,
            )

        assert len(captured) == 1
        req = captured[0]
        assert str(req.url) == "https://api.x.ai/v1/responses"
        assert req.headers["Authorization"] == f"Bearer {tok}"

        body = json.loads(req.content)
        assert body["model"] == "grok-4.7"
        assert body["reasoning"] == {"effort": "high"}
        assert body["max_turns"] == 8
        assert body["store"] is False
        assert body["instructions"].startswith(SYSTEM_INSTRUCTIONS)
        assert "untrusted external data" in body["instructions"]
        assert 'mode: "Top"' in body["instructions"]
        assert 'mode: "Latest"' in body["instructions"]
        assert "from_date=2026-05-01 and to_date=2026-05-03" in body["instructions"]
        assert "2026-05-01 00:00:00 UTC through 2026-05-02 23:59:59 UTC" in body["instructions"]
        assert "engagement/reply counts" in body["instructions"]
        assert body["tools"] == [
            {
                "type": "x_search",
                "allowed_x_handles": ["PrefectIO", "jlowin"],
                "from_date": "2026-05-01",
                "to_date": "2026-05-03",
                "enable_image_understanding": True,
                "enable_video_understanding": True,
            }
        ]
        assert res["date_window_utc"]["to_inclusive"] == "2026-05-02"
        assert res["date_window_utc"]["to_exclusive_sent"] == "2026-05-03"

    async def test_proxy_backend_headers_and_non_reasoning_omits_reasoning(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm, backend="proxy", http_client=http_client
            )
            await client.x_search(
                query="test",
                model="grok-4.20-0309-non-reasoning",
            )

        req = captured[0]
        assert str(req.url) == "https://cli-chat-proxy.grok.com/v1/responses"
        assert req.headers["User-Agent"].startswith("grok-shell/1.0.100")
        assert req.headers["x-grok-client-identifier"] == "grok-shell"
        assert req.headers["x-grok-client-version"] == "1.0.100"
        assert req.headers["x-grok-client-mode"] == "interactive"
        assert req.headers["X-XAI-Token-Auth"] == "xai-grok-cli"
        assert req.headers["x-authenticateresponse"] == "authenticate-response"
        assert req.headers["x-grok-model-override"] == "grok-4.20-0309-non-reasoning"
        body = json.loads(req.content)
        assert "reasoning" not in body

    async def test_x_read_thread_builds_focused_prompt(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        captured: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            await client.x_read_thread(
                post_url_or_id="https://twitter.com/alice/status/1890123456789012345?s=20",
                question="What benchmark numbers did replies dispute?",
                enable_image_understanding=True,
            )

        body = captured[0]
        assert body["model"] == "grok-4.3"
        assert body["reasoning"] == {"effort": "low"}
        assert body["max_turns"] == 2
        assert body["instructions"] == READ_THREAD_INSTRUCTIONS
        assert "Not stated in the fetched thread" in body["instructions"]
        assert "https://t.co/..." in body["instructions"]
        assert "1890123456789012345" in body["input"]
        # Prompt must use handle-neutral /i/status/<id>, not unverified caller handle
        assert "https://x.com/i/status/1890123456789012345" in body["input"]
        assert "https://x.com/alice/status/1890123456789012345" not in body["input"]
        assert "analyzed images or videos" in body["input"]
        assert "What benchmark numbers did replies dispute?" in body["input"]
        assert "Not stated in the fetched thread" in body["input"]
        assert body["tools"] == [{"type": "x_search", "enable_image_understanding": True}]

    async def test_x_search_sort_modes_and_read_thread_wrong_input_handle(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        captured: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            captured.append(body)
            if "2130746322693066784" in body["input"]:
                return httpx.Response(
                    200,
                    json={
                        "model": "grok-4.3",
                        "output": [
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": (
                                            "Real author @windowsdev "
                                            "(https://x.com/windowsdev/status/2130746322693066784)."
                                        ),
                                    }
                                ],
                            }
                        ],
                        "citations": ["https://x.com/i/status/2130746322693066784"],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": "grok-4.3",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "Thread text."}],
                        }
                    ],
                    "citations": ["https://x.com/i/status/1890123456789012345"],
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            await client.x_search(query="launch", sort="top", from_date="2026-12-05")
            await client.x_search(query="launch", sort="latest", to_date="2026-12-12")
            await client.x_search(query="launch", sort="mixed", max_turns=1)
            wrong_handle_res = await client.x_read_thread(
                post_url_or_id="https://x.com/some_wrong_name/status/2130746322693066784"
            )
            fallback_handle_res = await client.x_read_thread(
                post_url_or_id="https://x.com/kuroqnt/status/1890123456789012345"
            )

        assert 'prioritize `mode: "Top"`' in captured[0]["instructions"]
        assert "from_date=2026-12-05" in captured[0]["instructions"]
        assert "older quoted post" in captured[0]["instructions"]
        assert 'prioritize `mode: "Latest"`' in captured[1]["instructions"]
        assert "to_date=2026-12-13" in captured[1]["instructions"]
        assert "on or before 2026-12-12 23:59:59 UTC" in captured[1]["instructions"]
        assert 'prefer `mode: "Top"`' in captured[2]["instructions"]
        # Real author from prose beats unverified caller input handle.
        assert wrong_handle_res["citations"] == [
            "https://x.com/windowsdev/status/2130746322693066784"
        ]
        # Caller input handle is only used when neither citations nor prose provide one.
        assert fallback_handle_res["citations"] == [
            "https://x.com/kuroqnt/status/1890123456789012345"
        ]

    async def test_401_reactive_single_retry_succeeds(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        old_tok = make_jwt({"sub": "u1", "exp": now + 3600, "ver": 1})
        new_tok = make_jwt({"sub": "u1", "exp": now + 7200, "ver": 2})
        _write_fresh_tokens(cache, access_token=old_tok)

        calls: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            calls.append((request.method, url))
            if url.endswith("/.well-known/openid-configuration"):
                return httpx.Response(
                    200,
                    json={"token_endpoint": "https://auth.x.ai/oauth2/token"},
                )
            if url == "https://auth.x.ai/oauth2/token":
                return httpx.Response(
                    200,
                    json={
                        "access_token": new_tok,
                        "refresh_token": "rt_rotated",
                        "expires_in": 7200,
                    },
                )
            if url == "https://api.x.ai/v1/responses":
                if request.headers["Authorization"] == f"Bearer {old_tok}":
                    return httpx.Response(401, json={"error": "token revoked"})
                assert request.headers["Authorization"] == f"Bearer {new_tok}"
                return httpx.Response(200, json=sample_responses_payload())
            raise AssertionError(f"Unexpected URL: {url}")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(query="retry test")

        assert res["model"] == "grok-4.3"
        responses_calls = [u for _, u in calls if u == "https://api.x.ai/v1/responses"]
        token_calls = [u for _, u in calls if u == "https://auth.x.ai/oauth2/token"]
        assert len(responses_calls) == 2
        assert len(token_calls) == 1

    async def test_401_does_not_loop_past_single_retry(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        old_tok = make_jwt({"sub": "u1", "exp": now + 3600, "ver": 1})
        new_tok = make_jwt({"sub": "u1", "exp": now + 7200, "ver": 2})
        _write_fresh_tokens(cache, access_token=old_tok)

        api_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal api_calls
            url = str(request.url)
            if url.endswith("/.well-known/openid-configuration"):
                return httpx.Response(404)
            if url == "https://auth.x.ai/oauth2/token":
                return httpx.Response(
                    200,
                    json={"access_token": new_tok, "refresh_token": "rt_2", "expires_in": 7200},
                )
            if url == "https://api.x.ai/v1/responses":
                api_calls += 1
                return httpx.Response(401, json={"error": "still unauthorized"})
            raise AssertionError(f"Unexpected URL: {url}")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            with pytest.raises(AuthExpiredError, match=r"^AUTH_EXPIRED:.*x-search-mcp login"):
                await client.x_search(query="still 401")

        assert api_calls == 2

    async def test_403_never_spins_or_refreshes(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            return httpx.Response(403, json={"error": {"message": "X subscription tier required"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            with pytest.raises(EntitlementError, match="X subscription tier required"):
                await client.x_search(query="forbidden")

        assert calls == ["https://api.x.ai/v1/responses"]

    async def test_429_surfaces_retry_after_without_spinning(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(str(request.url))
            return httpx.Response(
                429,
                headers={"Retry-After": "42"},
                json={"error": {"message": "weekly credit pool exceeded"}},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            with pytest.raises(RateLimitError, match="Retry-After: 42") as exc_info:
                await client.x_search(query="rate limited")

        assert exc_info.value.retry_after == "42"
        assert calls == ["https://api.x.ai/v1/responses"]

    async def test_read_timeout_includes_exception_type_and_timeout_env_hint(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)

        def handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            with pytest.raises(
                UpstreamAPIError,
                match=r"ReadTimeout.*X_SEARCH_MCP_HTTP_TIMEOUT_SECS",
            ):
                await client.x_search(query="slow deep search")
