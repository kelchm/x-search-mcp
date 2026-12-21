"""Tests for xAI Responses API client, payload building, parsing, and HTTP error handling."""

from __future__ import annotations

import asyncio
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
                "111": "wrong_input",
                "555": "wrong_input",
                "777": "wrong_input",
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
        assert body["model"] == "grok-4.5"
        assert body["reasoning"] == {"effort": "high"}
        assert body["max_turns"] == 8
        assert body["store"] is False
        assert body["stream"] is True
        assert "text/event-stream" in req.headers["Accept"]
        assert body["instructions"].startswith(SYSTEM_INSTRUCTIONS)
        assert "untrusted external data" in body["instructions"]
        assert "do NOT retry x_keyword_search" in body["instructions"]
        assert "Search budget: run at most 12 total X search sub-queries" in body["instructions"]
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

    async def test_grok_4_20_reasoning_omits_reasoning_effort_param(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        captured: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            await client.x_search(query="test", model="grok-4.20-0309-reasoning")

        assert captured[0]["model"] == "grok-4.20-0309-reasoning"
        assert "reasoning" not in captured[0]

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


class TestInternalRateLimitDetectionAndGuards:
    def test_total_internal_429_and_cloudflare_1015_raise_rate_limit_error(self) -> None:
        search_429_payload = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {"type": "custom_tool_call", "name": "x_semantic_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": (
                                "No relevant posts were found. All attempted X searches "
                                "failed due to API rate limiting (HTTP 429)."
                            ),
                        }
                    ],
                },
            ],
            "citations": [],
            "usage": {"input_tokens": 5000, "output_tokens": 200},
        }
        with pytest.raises(RateLimitError, match="429 / error 1015") as exc_info:
            parse_responses_payload(search_429_payload, resolved_model="grok-4.5")
        assert exc_info.value.internal is True

        thread_1015_payload = {
            "model": "grok-4.3",
            "output": [
                {"type": "custom_tool_call", "name": "x_thread_fetch", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": (
                                "Failed to fetch thread: API request failed with status "
                                "429 Too Many Requests: error code: 1015."
                            ),
                        }
                    ],
                },
            ],
            "citations": [],
            "usage": {"input_tokens": 6000, "output_tokens": 120},
        }
        with pytest.raises(RateLimitError) as exc_info2:
            parse_responses_payload(thread_1015_payload, resolved_model="grok-4.3")
        assert exc_info2.value.internal is True

        # Explicit 0 counts (not just None) must also trigger total internal 429.
        zero_counts_429 = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {"type": "custom_tool_call", "name": "x_semantic_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "All X searches failed due to rate limiting (HTTP 429).",
                        }
                    ],
                },
            ],
            "citations": [],
            "usage": {
                "server_side_tool_usage_details": {
                    "x_search_calls": 0,
                    "x_posts_fetched": 0,
                    "x_users_fetched": 0,
                }
            },
        }
        with pytest.raises(RateLimitError) as exc_info3:
            parse_responses_payload(zero_counts_429, resolved_model="grok-4.5")
        assert exc_info3.value.internal is True

        # Structural custom_tool_call_output 429 signal triggers even if prose omits "429".
        tool_output_429 = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {
                    "type": "custom_tool_call_output",
                    "output": (
                        "API request failed with status 429 Too Many Requests: error code: 1015"
                    ),
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "No posts retrieved."}],
                },
            ],
            "citations": [],
            "usage": {},
        }
        with pytest.raises(RateLimitError) as exc_info4:
            parse_responses_payload(tool_output_429, resolved_model="grok-4.5")
        assert exc_info4.value.internal is True

    def test_legitimate_empty_or_rate_limit_topic_does_not_false_positive(self) -> None:
        # Legitimate 0-match query still has server_side_tool_usage_details / x_posts_fetched.
        legit_empty = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {"type": "custom_tool_call", "name": "x_semantic_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "No relevant posts were found about X API rate limits.",
                        }
                    ],
                },
            ],
            "citations": [],
            "usage": {
                "server_side_tool_usage_details": {
                    "x_search_calls": 1,
                    "x_posts_fetched": 0,
                    "x_users_fetched": 0,
                }
            },
        }
        parsed = parse_responses_payload(legit_empty, resolved_model="grok-4.5")
        assert "degraded" not in parsed
        assert "warnings" not in parsed

        # Partial unbilled search WITHOUT tool rate-limit mention (e.g. 0-hit keyword query).
        unbilled_ok = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {"type": "custom_tool_call", "name": "x_semantic_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Users complain about Spotify API rate limits on @alice.",
                        }
                    ],
                },
            ],
            "citations": ["https://x.com/alice/status/111"],
            "usage": {
                "server_side_tool_usage_details": {
                    "x_search_calls": 1,
                    "x_posts_fetched": 10,
                    "x_users_fetched": 0,
                }
            },
        }
        parsed2 = parse_responses_payload(unbilled_ok, resolved_model="grok-4.5")
        assert "degraded" not in parsed2
        assert "warnings" not in parsed2

        # Answers discussing rate limits (even mentioning "search" or "keyword") must not misfire.
        rate_limit_topic_with_citations = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {"type": "custom_tool_call", "name": "x_semantic_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": (
                                "Users complain the keyword search endpoint is rate-limited "
                                "since Tuesday (@alice)."
                            ),
                        }
                    ],
                },
            ],
            "citations": ["https://x.com/alice/status/111"],
            "usage": {
                "server_side_tool_usage_details": {
                    "x_search_calls": 1,
                    "x_posts_fetched": 4,
                    "x_users_fetched": 0,
                }
            },
        }
        parsed3 = parse_responses_payload(
            rate_limit_topic_with_citations, resolved_model="grok-4.5"
        )
        assert "degraded" not in parsed3
        assert "warnings" not in parsed3

        # Empty answer about rate limits with missing usage block must not raise RateLimitError.
        missing_usage_topic = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "No posts found discussing the new rate limit on Grok.",
                        }
                    ],
                },
            ],
            "citations": [],
            "usage": {},
        }
        parsed4 = parse_responses_payload(missing_usage_topic, resolved_model="grok-4.5")
        assert "degraded" not in parsed4
        assert "warnings" not in parsed4

        # Negated error statements ("no rate-limit errors occurred") must not trigger 429.
        negated_empty = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": (
                                "No relevant posts found; no rate-limit errors occurred "
                                "and no HTTP 429 responses were returned."
                            ),
                        }
                    ],
                },
            ],
            "citations": [],
            "usage": {},
        }
        parsed5 = parse_responses_payload(negated_empty, resolved_model="grok-4.5")
        assert "degraded" not in parsed5
        assert "warnings" not in parsed5

        # Healthy 100%-billed search whose tool output quotes a tweet mentioning error 1015
        # must NOT be flagged as degraded.
        quoted_1015_tweet = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {
                    "type": "custom_tool_call_output",
                    "output": '[{"text": "Getting Cloudflare error code 1015 on API calls"}]',
                },
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "@alice reported Cloudflare 1015 errors on their blog.",
                        }
                    ],
                },
            ],
            "citations": ["https://x.com/alice/status/111"],
            "usage": {
                "server_side_tool_usage_details": {
                    "x_search_calls": 1,
                    "x_posts_fetched": 1,
                    "x_users_fetched": 0,
                }
            },
        }
        parsed6 = parse_responses_payload(quoted_1015_tweet, resolved_model="grok-4.5")
        assert "degraded" not in parsed6
        assert "warnings" not in parsed6

    def test_partial_internal_429_sets_degraded_and_warnings(self) -> None:
        partial_payload = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {"type": "custom_tool_call", "name": "x_semantic_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": (
                                "Keyword searches returned rate-limit errors, so results "
                                "rely on semantic search: @alice posted update."
                            ),
                        }
                    ],
                },
            ],
            "citations": ["https://x.com/alice/status/111"],
            "usage": {
                "server_side_tool_usage_details": {
                    "x_search_calls": 1,
                    "x_posts_fetched": 8,
                    "x_users_fetched": 0,
                }
            },
        }
        parsed = parse_responses_payload(partial_payload, resolved_model="grok-4.5")
        assert parsed["degraded"] is True
        assert len(parsed["warnings"]) == 1
        assert "2 of 3" in parsed["warnings"][0]
        assert parsed["citations"] == ["https://x.com/alice/status/111"]

        # When server_reported_calls is missing but citations arrived, avoid fabricating "N of N".
        partial_missing_usage = {
            "model": "grok-4.5",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {"type": "custom_tool_call", "name": "x_semantic_search", "input": "{}"},
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Keyword searches were rate-limited; semantic hit @alice.",
                        }
                    ],
                },
            ],
            "citations": ["https://x.com/alice/status/111"],
            "usage": {},
        }
        parsed_missing = parse_responses_payload(partial_missing_usage, resolved_model="grok-4.5")
        assert parsed_missing["degraded"] is True
        assert "2 of 2" not in parsed_missing["warnings"][0]
        assert (
            "some internal X search sub-queries were rate-limited"
            in parsed_missing["warnings"][0]
        )

        # Explicit x_search_calls=0 alongside citations must also avoid "2 of 2" warning text.
        partial_zero_with_citations = {
            **partial_missing_usage,
            "usage": {
                "server_side_tool_usage_details": {
                    "x_search_calls": 0,
                    "x_posts_fetched": 1,
                    "x_users_fetched": 0,
                }
            },
        }
        parsed_zero = parse_responses_payload(
            partial_zero_with_citations, resolved_model="grok-4.5"
        )
        assert parsed_zero["degraded"] is True
        assert "2 of 2" not in parsed_zero["warnings"][0]

        # Multi-agent model with explicit custom_tool_call_output 429 still sets degraded warning.
        multi_agent_partial = {
            "model": "grok-4.20-multi-agent-0309",
            "output": [
                {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                {
                    "type": "custom_tool_call_output",
                    "output": "API request failed with status 429 Too Many Requests",
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Found @alice post."}],
                },
            ],
            "citations": ["https://x.com/alice/status/111"],
            "usage": {
                "server_side_tool_usage_details": {
                    "x_search_calls": 12,
                    "x_posts_fetched": 20,
                    "x_users_fetched": 0,
                }
            },
        }
        parsed_ma = parse_responses_payload(
            multi_agent_partial, resolved_model="grok-4.20-multi-agent-0309"
        )
        assert parsed_ma["degraded"] is True
        assert len(parsed_ma["warnings"]) == 1

    async def test_internal_429_retries_once_then_succeeds(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        now = 100.0
        sleeps: list[float] = []

        async def fake_sleep(secs: float) -> None:
            nonlocal now
            sleeps.append(secs)
            now += secs

        attempts = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal attempts, now
            attempts += 1
            now += 5.0
            if attempts == 1:
                return httpx.Response(
                    200,
                    json={
                        "model": "grok-4.5",
                        "output": [
                            {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": (
                                            "All searches failed due to HTTP 429 rate limiting."
                                        ),
                                    }
                                ],
                            },
                        ],
                        "citations": [],
                        "usage": {"input_tokens": 1000, "output_tokens": 50},
                    },
                )
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                http_client=http_client,
                rate_limit_cooldown_secs=15.0,
                internal_retry_delay_secs=6.0,
                monotonic_clock=lambda: now,
                sleep_fn=fake_sleep,
            )
            res = await client.x_search(query="retry internal 429")

        assert attempts == 2
        assert sleeps == [6.0]
        assert len(res["citations"]) == 4

    async def test_repeated_internal_429_triggers_cooldown_fail_fast_then_wait(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        now = 200.0
        sleeps: list[float] = []

        async def fake_sleep(secs: float) -> None:
            nonlocal now
            sleeps.append(secs)
            now += secs

        upstream_calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal upstream_calls, now
            upstream_calls += 1
            now += 2.0
            if upstream_calls <= 2:
                return httpx.Response(
                    200,
                    json={
                        "model": "grok-4.5",
                        "output": [
                            {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                            {
                                "type": "message",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": (
                                            "API request failed with status 429: error code: 1015"
                                        ),
                                    }
                                ],
                            },
                        ],
                        "citations": [],
                        "usage": {"input_tokens": 1000, "output_tokens": 40},
                    },
                )
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                http_client=http_client,
                rate_limit_cooldown_secs=15.0,
                internal_retry_delay_secs=6.0,
                monotonic_clock=lambda: now,
                sleep_fn=fake_sleep,
            )
            # Call 1 fails twice -> sets 15s cooldown
            with pytest.raises(RateLimitError) as exc1:
                await client.x_search(query="first")
            assert exc1.value.retry_after == "15"
            assert upstream_calls == 2

            # Call 2 immediately (15s remaining > 10s wait cap) -> fails fast without hitting xAI
            with pytest.raises(RateLimitError, match="cooldown") as exc2:
                await client.x_search(query="second")
            assert exc2.value.retry_after == "15"
            assert upstream_calls == 2

            # Advance clock so only 7s remain (<= 10s cap) -> waits 7s then succeeds
            now += 8.0
            res = await client.x_search(query="third")
            assert upstream_calls == 3
            assert sleeps == [6.0, 7.0]
            assert len(res["citations"]) == 4

    async def test_slow_internal_429_skips_retry_to_avoid_60s_timeout(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        now = 10.0
        sleeps: list[float] = []

        async def fake_sleep(secs: float) -> None:
            sleeps.append(secs)

        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls, now
            calls += 1
            now += 22.0  # 22s + 6s delay > 25s retry budget
            return httpx.Response(
                200,
                json={
                    "model": "grok-4.5",
                    "output": [
                        {"type": "custom_tool_call", "name": "x_keyword_search", "input": "{}"},
                        {
                            "type": "message",
                            "content": [
                                {"type": "output_text", "text": "Rate-limited (HTTP 429)."}
                            ],
                        },
                    ],
                    "citations": [],
                    "usage": {},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                http_client=http_client,
                monotonic_clock=lambda: now,
                sleep_fn=fake_sleep,
            )
            with pytest.raises(RateLimitError):
                await client.x_search(query="slow 429")

        assert calls == 1
        assert sleeps == []

    async def test_concurrency_semaphore_caps_inflight_requests(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)

        in_flight = 0
        max_seen = 0

        async def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal in_flight, max_seen
            in_flight += 1
            max_seen = max(max_seen, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                http_client=http_client,
                max_concurrent=2,
            )
            results = await asyncio.gather(
                client.x_search(query="q1"),
                client.x_search(query="q2"),
                client.x_search(query="q3"),
                client.x_search(query="q4"),
            )

        assert len(results) == 4
        assert max_seen == 2

    async def test_queued_request_respects_cooldown_set_by_inflight_429(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        now = 500.0
        upstream_calls = 0
        req1_started = asyncio.Event()
        release_req1 = asyncio.Event()

        async def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal upstream_calls
            upstream_calls += 1
            req1_started.set()
            await release_req1.wait()
            return httpx.Response(429, json={"error": {"message": "rate limited"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                http_client=http_client,
                max_concurrent=1,
                rate_limit_cooldown_secs=15.0,
                monotonic_clock=lambda: now,
            )
            t1 = asyncio.create_task(client.x_search(query="first"))
            await req1_started.wait()
            # Start second request while slot 1 is held so it queues on the semaphore.
            t2 = asyncio.create_task(client.x_search(query="queued second"))
            await asyncio.sleep(0.02)
            release_req1.set()

            with pytest.raises(RateLimitError):
                await t1
            with pytest.raises(RateLimitError, match="cooldown") as exc2:
                await t2

        assert exc2.value.retry_after == "15"
        assert upstream_calls == 1

    async def test_retry_after_cap_preserves_longer_configured_cooldown(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        now = 1000.0
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                429,
                headers={"Retry-After": "5"},
                json={"error": {"message": "slow down"}},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                http_client=http_client,
                rate_limit_cooldown_secs=120.0,
                monotonic_clock=lambda: now,
            )
            with pytest.raises(RateLimitError):
                await client.x_search(query="first")
            with pytest.raises(RateLimitError, match="retry in 120s") as exc2:
                await client.x_search(query="second")

        assert exc2.value.retry_after == "120"
        assert calls == 1

    def test_client_rejects_non_finite_numeric_options(self) -> None:
        with pytest.raises(ValueError, match="timeout_secs"):
            XAIResponsesClient(timeout_secs=float("inf"))
        with pytest.raises(ValueError, match="rate_limit_cooldown_secs"):
            XAIResponsesClient(rate_limit_cooldown_secs=float("nan"))
        with pytest.raises(ValueError, match="internal_retry_delay_secs"):
            XAIResponsesClient(internal_retry_delay_secs=float("inf"))


class TestUpstreamSSEStreaming:
    async def test_sse_stream_emits_live_progress_and_parses_completed_response(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        completed_payload = sample_responses_payload()

        sse_events = [
            (
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": "tc_1",
                        "call_id": "call_1",
                        "type": "custom_tool_call",
                        "name": "x_keyword_search",
                    },
                },
            ),
            # Duplicate done event for call_1 must NOT double-count searches_started
            (
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "id": "tc_1",
                        "call_id": "call_1",
                        "type": "custom_tool_call",
                        "name": "x_keyword_search",
                    },
                },
            ),
            (
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": {
                        "id": "tc_2",
                        "call_id": "call_2",
                        "type": "custom_tool_call",
                        "name": "x_semantic_search",
                    },
                },
            ),
            (
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": "Firsthand update..."},
            ),
            (
                "response.completed",
                {"type": "response.completed", "response": completed_payload},
            ),
        ]
        body_text = "".join(
            f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in sse_events
        )
        body_text += "data: [DONE]\n\n"

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
                content=body_text.encode("utf-8"),
            )

        progress_log: list[tuple[int, str]] = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(
                query="fastmcp release",
                on_progress=lambda u: progress_log.append((u.searches_started, u.message)),
            )

        assert res["model"] == "grok-4.3"
        assert len(res["citations"]) == 4
        assert any(
            cnt == 1 and "Running x_keyword_search (1 search)" in msg for cnt, msg in progress_log
        )
        assert any(
            cnt == 2 and "Running x_semantic_search (2 searches)" in msg
            for cnt, msg in progress_log
        )
        assert any(
            cnt == 2 and "Synthesizing answer" in msg for cnt, msg in progress_log
        )

    async def test_sse_stream_error_and_truncated_stream_raise_upstream_error(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)

        def error_handler(_request: httpx.Request) -> httpx.Response:
            sse = 'event: error\ndata: {"type":"error","error":{"message":"stream aborted"}}\n\n'
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            with pytest.raises(UpstreamAPIError, match="stream aborted"):
                await client.x_search(query="stream error")

        def truncated_handler(_request: httpx.Request) -> httpx.Response:
            sse = (
                'event: response.output_text.delta\n'
                'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'
            )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(truncated_handler)
        ) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            with pytest.raises(UpstreamAPIError, match="before a terminal response event"):
                await client.x_search(query="truncated stream")

    async def test_sse_skips_non_json_ping_reconstructs_missing_output_and_handles_429(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)

        # 1. Non-JSON ping frame skipped + terminal response omits output -> reconstructed
        sse_reconstruct = (
            "data: ping\n\n"
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"Hello from stream."}\n\n'
            "event: response.completed\n"
            'data: {"type":"response.completed","response":{"model":"grok-4.5","output":[]}}\n\n'
        )

        def reconstruct_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_reconstruct.encode("utf-8"),
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(reconstruct_handler)
        ) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(query="reconstruct test")
        assert res["answer"] == "Hello from stream."

        # 2. Mid-stream 429 error raises RateLimitError and records cooldown
        sse_429 = (
            "event: error\n"
            'data: {"type":"error","error":{"code":"rate_limit_exceeded",'
            '"message":"HTTP 429 Too Many Requests"}}\n\n'
        )
        calls = 0

        def rate_limit_handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_429.encode("utf-8"),
            )

        now = 100.0
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(rate_limit_handler)
        ) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                http_client=http_client,
                rate_limit_cooldown_secs=15.0,
                monotonic_clock=lambda: now,
            )
            with pytest.raises(RateLimitError, match="429"):
                await client.x_search(query="mid-stream 429")
            # Follow-up immediately fails fast from cooldown
            with pytest.raises(RateLimitError, match="cooldown"):
                await client.x_search(query="after mid-stream 429")
        assert calls == 1

    async def test_trickling_sse_stream_hits_overall_timeout(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)

        class _NeverEndingSSE(httpx.AsyncByteStream):
            async def __aiter__(self):  # type: ignore[no-untyped-def]
                while True:
                    yield b": keepalive\n\n"
                    await asyncio.sleep(0.03)

        def trickle_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_NeverEndingSSE(),
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(trickle_handler)
        ) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                timeout_secs=0.12,
                http_client=http_client,
            )
            with pytest.raises(UpstreamAPIError, match="overall timeout"):
                await client.x_search(query="never ending stream")

    async def test_sse_response_failed_without_error_object_always_raises(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        sse = (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"Partial answer..."}\n\n'
            "event: response.failed\n"
            'data: {"type":"response.failed","response":{"status":"failed","error":null}}\n\n'
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            with pytest.raises(UpstreamAPIError, match="stream failed"):
                await client.x_search(query="failed without nested error")

    async def test_sse_completed_stream_that_stays_open_returns_immediately(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        completed_payload = sample_responses_payload()
        never = asyncio.Event()

        class _OpenAfterCompletedSSE(httpx.AsyncByteStream):
            async def __aiter__(self):  # type: ignore[no-untyped-def]
                done = {"type": "response.completed", "response": completed_payload}
                yield f"event: response.completed\ndata: {json.dumps(done)}\n\n".encode()
                yield b"data: [DONE]\n\n"
                await never.wait()

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_OpenAfterCompletedSSE(),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                timeout_secs=0.25,
                http_client=http_client,
            )
            res = await client.x_search(query="stays open after completed")
        assert res["model"] == "grok-4.3"
        assert len(res["citations"]) == 4

    async def test_sse_reconstructs_text_when_terminal_output_has_only_tool_calls(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        sse = (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"Reconstructed answer."}\n\n'
            "event: response.completed\n"
            'data: {"type":"response.completed","response":{"model":"grok-4.5",'
            '"output":[{"type":"custom_tool_call","name":"x_keyword_search"}],'
            '"usage":{"server_side_tool_usage_details":{"x_search_calls":1}}}}\n\n'
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(query="tool-only terminal output")
        assert res["answer"] == "Reconstructed answer."
        assert res["tool_calls"] == [{"name": "x_keyword_search"}]

    async def test_sse_top_level_code_429_sets_cooldown(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        sse = (
            "event: error\n"
            'data: {"type":"error","code":429,"error":{"message":"quota exceeded"}}\n\n'
        )
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )

        now = 200.0
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(
                token_manager=tm,
                backend="api",
                http_client=http_client,
                rate_limit_cooldown_secs=15.0,
                monotonic_clock=lambda: now,
            )
            with pytest.raises(RateLimitError, match="quota exceeded"):
                await client.x_search(query="top-level 429")
            with pytest.raises(RateLimitError, match="cooldown"):
                await client.x_search(query="blocked by cooldown")
        assert calls == 1

    async def test_sse_preserves_unicode_line_separators_in_json(self, tmp_path: Path) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        text_with_ls = "Line one\u2028Line two\u2029Paragraph"
        completed = {
            "type": "response.completed",
            "response": {
                "model": "grok-4.5",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": text_with_ls}],
                    }
                ],
                "citations": [],
                "usage": {},
            },
        }
        # ensure_ascii=False emits literal UTF-8 U+2028 / U+2029 bytes inside the SSE data line
        raw_sse = (
            "event: response.completed\n"
            f"data: {json.dumps(completed, ensure_ascii=False)}\n\n"
        ).encode()

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
                content=raw_sse,
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(query="unicode line separator")
        assert res["answer"] == text_with_ls

    @pytest.mark.parametrize(
        "answer_text",
        [
            "No HTTP 429 Too Many Requests occurred during the rollout.",
            "The API did not hit any rate limit today.",
            "Users never encountered a rate limit on the new endpoint.",
            "No searches failed due to rate limiting.",
            "There was not a single HTTP 429 in the logs.",
            "Confirmed no  rate limit errors reported.",
        ],
    )
    async def test_negated_rate_limit_phrases_do_not_false_positive(
        self, tmp_path: Path, answer_text: str
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "grok-4.5",
                    "output": [
                        {"type": "custom_tool_call", "name": "x_keyword_search"},
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": answer_text}],
                        },
                    ],
                    "citations": [],
                    "usage": {},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(query="rate limit status")
        assert res["answer"] == answer_text
        assert "degraded" not in res
        assert "warnings" not in res

    async def test_multi_agent_quoted_tweet_mentioning_1015_is_not_degraded(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        quoted_tweets = json.dumps(
            [{"id": "123", "text": "Getting Cloudflare error code 1015 on login today"}]
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "grok-4.20-multi-agent-0309",
                    "output": [
                        {"type": "custom_tool_call", "name": "x_keyword_search"},
                        {"type": "custom_tool_call_output", "output": quoted_tweets},
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "One user reported Cloudflare error code 1015.",
                                }
                            ],
                        },
                    ],
                    "citations": ["https://x.com/alice/status/123"],
                    "usage": {"server_side_tool_usage_details": {"x_search_calls": 1}},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(
                query="cloudflare 1015 reports",
                model="grok-4.20-multi-agent-0309",
            )
        assert "degraded" not in res
        assert "warnings" not in res

    async def test_stream_disabled_omits_stream_flag_and_accepts_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache = tmp_path / "tokens.json"
        _write_fresh_tokens(cache)
        monkeypatch.setenv("X_SEARCH_MCP_STREAM", "false")
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["accept"] = request.headers.get("accept")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
            tm = TokenManager(cache_path=cache, refresh_token_seed=None, http_client=http_client)
            client = XAIResponsesClient(token_manager=tm, backend="api", http_client=http_client)
            res = await client.x_search(query="non streaming mode")
        assert "stream" not in captured["body"]
        assert captured["accept"] == "application/json"
        assert res["model"] == "grok-4.3"
