"""Tests for FastMCP Streamable HTTP gateway compatibility and stdio transport."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.conftest import make_jwt, sample_responses_payload
from x_search_mcp.auth import TokenManager, TokenState, write_token_file_atomic
from x_search_mcp.client import XAIResponsesClient
from x_search_mcp.server import create_http_app, create_mcp_server

MCP_ACCEPT = "application/json, text/event-stream"


def _parse_mcp_http_body(response: httpx.Response) -> dict[str, Any]:
    """Parse either JSON or SSE ``data: {...}`` MCP HTTP responses."""
    ctype = response.headers.get("content-type", "")
    if "application/json" in ctype:
        return response.json()
    for line in response.text.splitlines():
        if line.startswith("data: "):
            return json.loads(line[len("data: ") :])
    raise AssertionError(f"Could not parse MCP response body: {response.text!r}")


class TestFastMCPHttpGatewayCompatibility:
    async def test_http_no_redirects_offline_init_tools_list_and_healthz(
        self, tmp_path: Path
    ) -> None:
        # Missing token cache and failing transport prove startup/init/tools/list stay 100% offline.
        network_calls: list[str] = []

        def fail_on_network(request: httpx.Request) -> httpx.Response:
            network_calls.append(str(request.url))
            raise AssertionError(f"Unexpected network call during offline handshake: {request.url}")

        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_on_network)) as http_client:
            tm = TokenManager(
                cache_path=tmp_path / "missing-tokens.json",
                refresh_token_seed=None,
                http_client=http_client,
            )
            client = XAIResponsesClient(token_manager=tm, http_client=http_client)
            app = create_http_app(client=client, bearer_token=None)

            async with app.router.lifespan_context(app):
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://testserver",
                    follow_redirects=False,
                ) as api:
                    # 1. /healthz returns 200 even when completely unauthenticated
                    health = await api.get("/healthz")
                    assert health.status_code == 200
                    assert health.json() == {"status": "ok"}

                    # 2. POST /mcp initialize returns 200 with zero 3xx redirects
                    t0 = time.monotonic()
                    init_resp = await api.post(
                        "/mcp",
                        headers={"Accept": MCP_ACCEPT},
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": {},
                                "clientInfo": {"name": "pytest", "version": "1.0"},
                            },
                        },
                    )
                    elapsed_ms = (time.monotonic() - t0) * 1000
                    assert init_resp.status_code == 200
                    assert "location" not in init_resp.headers
                    assert elapsed_ms < 500

                    # 3. Stateless tools/list works with NO mcp-session-id header and returns
                    #    EXACTLY the two read-only tools.
                    list_resp = await api.post(
                        "/mcp",
                        headers={"Accept": MCP_ACCEPT},
                        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                    )
                    assert list_resp.status_code == 200
                    payload = _parse_mcp_http_body(list_resp)
                    tools = payload["result"]["tools"]
                    names = sorted(t["name"] for t in tools)
                    assert names == ["x_read_thread", "x_search", "x_search_result"]
                    for tool in tools:
                        assert tool["annotations"]["readOnlyHint"] is True
                        # FastMCP Context injection must never leak into tool inputSchema.
                        assert "ctx" not in tool["inputSchema"].get("properties", {})
                    search_tool = next(t for t in tools if t["name"] == "x_search")
                    sort_prop = search_tool["inputSchema"]["properties"]["sort"]
                    assert sort_prop["default"] == "mixed"
                    assert set(sort_prop["enum"]) == {"mixed", "top", "latest"}

        assert network_calls == []

    async def test_auth_expired_returns_mcp_tool_error_over_http_200(
        self, tmp_path: Path
    ) -> None:
        tm = TokenManager(
            cache_path=tmp_path / "missing-tokens.json",
            refresh_token_seed=None,
        )
        xai_client = XAIResponsesClient(token_manager=tm)
        app = create_http_app(client=xai_client, bearer_token=None)

        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
                follow_redirects=False,
            ) as api,
        ):
            resp = await api.post(
                "/mcp",
                headers={"Accept": MCP_ACCEPT},
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "x_search",
                        "arguments": {"query": "test auth expired"},
                    },
                },
            )

        # Must be HTTP 200 with isError: true — NEVER HTTP 401!
        assert resp.status_code == 200
        body = _parse_mcp_http_body(resp)
        result = body["result"]
        assert result["isError"] is True
        text = result["content"][0]["text"]
        assert text.startswith("AUTH_EXPIRED:")
        assert "x-search-mcp login" in text

    async def test_bearer_token_middleware_enforces_401_on_mcp_not_healthz(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": now + 3600}),
                refresh_token="rt_ok",
                expires_at=now + 3600,
            ),
        )

        def upstream_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(upstream_handler)
        ) as upstream_http:
            tm = TokenManager(
                cache_path=cache, refresh_token_seed=None, http_client=upstream_http
            )
            xai_client = XAIResponsesClient(token_manager=tm, http_client=upstream_http)
            app = create_http_app(client=xai_client, bearer_token="super-secret-token")

            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver",
                    follow_redirects=False,
                ) as api,
            ):
                # /healthz stays 200 without bearer token (both GET and HEAD)
                health = await api.get("/healthz")
                assert health.status_code == 200
                health_head = await api.head("/healthz")
                assert health_head.status_code == 200

                # Missing bearer token -> 401
                r_missing = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                )
                assert r_missing.status_code == 401
                assert r_missing.headers.get("www-authenticate") == "Bearer"

                # Wrong bearer token -> 401
                r_wrong = await api.post(
                    "/mcp",
                    headers={
                        "Accept": MCP_ACCEPT,
                        "Authorization": "Bearer wrong-token",
                    },
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                )
                assert r_wrong.status_code == 401

                # Valid bearer token -> 200 and tool call works end-to-end
                r_ok = await api.post(
                    "/mcp",
                    headers={
                        "Accept": MCP_ACCEPT,
                        "Authorization": "Bearer super-secret-token",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "x_search",
                            "arguments": {"query": "fastmcp", "depth": "quick"},
                        },
                    },
                )
                assert r_ok.status_code == 200
                body = _parse_mcp_http_body(r_ok)
                assert body["result"].get("isError") is not True
                structured = body["result"].get("structuredContent")
                if structured is None:
                    structured = json.loads(body["result"]["content"][0]["text"])
                assert structured["model"] == "grok-4.3"
                assert len(structured["citations"]) == 4

    async def test_trailing_slash_does_not_emit_3xx_redirect(self, tmp_path: Path) -> None:
        mcp = create_mcp_server(
            client=XAIResponsesClient(
                token_manager=TokenManager(
                    cache_path=tmp_path / "missing.json", refresh_token_seed=None
                )
            )
        )
        app = create_http_app(mcp=mcp, bearer_token=None)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
                follow_redirects=False,
            ) as api,
        ):
            resp = await api.post(
                "/mcp/",
                headers={"Accept": MCP_ACCEPT},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
        assert resp.status_code == 404

    async def test_loopback_host_origin_protection_blocks_dns_rebinding(
        self, tmp_path: Path
    ) -> None:
        app = create_http_app(
            client=XAIResponsesClient(
                token_manager=TokenManager(
                    cache_path=tmp_path / "missing.json", refresh_token_seed=None
                )
            ),
            bearer_token=None,
            host_origin_protection="auto",
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:8000",
                follow_redirects=False,
            ) as api,
        ):
            r_ok = await api.post(
                "/mcp",
                headers={"Accept": MCP_ACCEPT},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            r_bad_host = await api.post(
                "/mcp",
                headers={"Accept": MCP_ACCEPT, "Host": "evil.example"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            r_bad_origin = await api.post(
                "/mcp",
                headers={"Accept": MCP_ACCEPT, "Origin": "https://evil.example"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
        assert r_ok.status_code == 200
        assert r_bad_host.status_code == 421
        assert r_bad_origin.status_code == 403

    async def test_bearer_token_strips_trailing_newline_and_rejects_whitespace_only(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="whitespace-only"):
            create_http_app(bearer_token="   \n")

        app = create_http_app(
            client=XAIResponsesClient(
                token_manager=TokenManager(
                    cache_path=tmp_path / "missing.json", refresh_token_seed=None
                )
            ),
            bearer_token="secret-with-newline\n",
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
                follow_redirects=False,
            ) as api,
        ):
            r_ok = await api.post(
                "/mcp",
                headers={
                    "Accept": MCP_ACCEPT,
                    "Authorization": "Bearer secret-with-newline",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
        assert r_ok.status_code == 200

    async def test_stateless_http_streams_progress_heartbeats_when_token_provided(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": now + 3600}),
                refresh_token="rt_ok",
                expires_at=now + 3600,
            ),
        )

        async def slow_upstream(_request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.18)
            return httpx.Response(200, json=sample_responses_payload())

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(slow_upstream)
        ) as upstream_http:
            tm = TokenManager(
                cache_path=cache, refresh_token_seed=None, http_client=upstream_http
            )
            xai_client = XAIResponsesClient(token_manager=tm, http_client=upstream_http)
            mcp = create_mcp_server(client=xai_client, progress_interval_secs=0.05)
            app = create_http_app(mcp=mcp, bearer_token=None)

            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver",
                    follow_redirects=False,
                ) as api,
            ):
                # With progressToken -> emits notifications/progress SSE frames before result
                resp = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "x_search",
                            "arguments": {"query": "slow search", "depth": "quick"},
                            "_meta": {"progressToken": "prog-10"},
                        },
                    },
                )
                assert resp.status_code == 200
                events = [
                    json.loads(line[len("data: ") :])
                    for line in resp.text.splitlines()
                    if line.startswith("data: ")
                ]
                progress_events = [
                    e for e in events if e.get("method") == "notifications/progress"
                ]
                result_events = [e for e in events if e.get("id") == 10]
                assert len(progress_events) >= 2
                assert progress_events[0]["params"]["progressToken"] == "prog-10"
                assert "x_search (quick)" in progress_events[0]["params"]["message"]
                assert len(result_events) == 1
                assert result_events[0]["result"]["isError"] is False

                # Without progressToken -> no progress frames, still succeeds cleanly
                resp_no_tok = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {
                            "name": "x_search",
                            "arguments": {"query": "no progress token", "depth": "quick"},
                        },
                    },
                )
                assert resp_no_tok.status_code == 200
                events_no_tok = [
                    json.loads(line[len("data: ") :])
                    for line in resp_no_tok.text.splitlines()
                    if line.startswith("data: ")
                ]
                assert not [
                    e for e in events_no_tok if e.get("method") == "notifications/progress"
                ]
                assert len([e for e in events_no_tok if e.get("id") == 11]) == 1

    async def test_internal_429_surfaces_as_mcp_tool_error_over_http_200(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": now + 3600}),
                refresh_token="rt_ok",
                expires_at=now + 3600,
            ),
        )

        def rate_limited_upstream(_request: httpx.Request) -> httpx.Response:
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
                                    "text": "All X searches failed: status 429 error code: 1015.",
                                }
                            ],
                        },
                    ],
                    "citations": [],
                    "usage": {},
                },
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(rate_limited_upstream)
        ) as upstream_http:
            tm = TokenManager(
                cache_path=cache, refresh_token_seed=None, http_client=upstream_http
            )
            xai_client = XAIResponsesClient(
                token_manager=tm,
                http_client=upstream_http,
                internal_retry_delay_secs=0.0,
            )
            app = create_http_app(client=xai_client, bearer_token=None)

            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver",
                    follow_redirects=False,
                ) as api,
            ):
                resp = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {
                            "name": "x_search",
                            "arguments": {"query": "test 1015"},
                        },
                    },
                )

        assert resp.status_code == 200
        body = _parse_mcp_http_body(resp)
        assert body["result"]["isError"] is True
        assert "429 / error 1015" in body["result"]["content"][0]["text"]

    async def test_hybrid_sync_wait_handoff_and_x_search_result_end_to_end(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": now + 3600}),
                refresh_token="rt_ok",
                expires_at=now + 3600,
            ),
        )
        release_stream = asyncio.Event()
        completed_payload = sample_responses_payload()

        class _SlowSSEStream(httpx.AsyncByteStream):
            async def __aiter__(self):  # type: ignore[no-untyped-def]
                added = {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": "tc_1",
                        "call_id": "c_1",
                        "type": "custom_tool_call",
                        "name": "x_keyword_search",
                    },
                }
                yield (
                    f"event: response.output_item.added\ndata: {json.dumps(added)}\n\n"
                ).encode()
                await release_stream.wait()
                done = {"type": "response.completed", "response": completed_payload}
                yield f"event: response.completed\ndata: {json.dumps(done)}\n\n".encode()

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_SlowSSEStream(),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream_http:
            tm = TokenManager(
                cache_path=cache, refresh_token_seed=None, http_client=upstream_http
            )
            xai_client = XAIResponsesClient(token_manager=tm, http_client=upstream_http)
            mcp = create_mcp_server(
                client=xai_client,
                progress_interval_secs=0.0,
                sync_wait_secs=0.08,
            )
            app = create_http_app(mcp=mcp, bearer_token=None)

            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver",
                    follow_redirects=False,
                ) as api,
            ):
                # 1. Slow x_search exceeds sync_wait_secs=0.08 -> hands off job_id with SSE progress
                r1 = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={
                        "jsonrpc": "2.0",
                        "id": 20,
                        "method": "tools/call",
                        "params": {
                            "name": "x_search",
                            "arguments": {"query": "slow deep search", "depth": "deep"},
                        },
                    },
                )
                assert r1.status_code == 200
                b1 = _parse_mcp_http_body(r1)
                assert b1["result"]["isError"] is False
                handoff = b1["result"].get("structuredContent") or json.loads(
                    b1["result"]["content"][0]["text"]
                )
                assert handoff["status"] == "running"
                job_id = handoff["job_id"]
                assert job_id.startswith("xs_")
                assert handoff["searches_started"] == 1
                assert "x_keyword_search" in handoff["progress"]

                # 2. Release upstream stream and retrieve completed result via x_search_result
                release_stream.set()
                r2 = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={
                        "jsonrpc": "2.0",
                        "id": 21,
                        "method": "tools/call",
                        "params": {
                            "name": "x_search_result",
                            "arguments": {"job_id": job_id, "wait_secs": 2.0},
                        },
                    },
                )
                assert r2.status_code == 200
                b2 = _parse_mcp_http_body(r2)
                assert b2["result"]["isError"] is False
                final = b2["result"].get("structuredContent") or json.loads(
                    b2["result"]["content"][0]["text"]
                )
                assert final["model"] == "grok-4.3"
                assert len(final["citations"]) == 4

                # 3. Unknown job_id surfaces cleanly as MCP ToolError over HTTP 200
                r3 = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={
                        "jsonrpc": "2.0",
                        "id": 22,
                        "method": "tools/call",
                        "params": {
                            "name": "x_search_result",
                            "arguments": {"job_id": "xs_does_not_exist"},
                        },
                    },
                )
                assert r3.status_code == 200
                b3 = _parse_mcp_http_body(r3)
                assert b3["result"]["isError"] is True
                assert "Unknown or expired" in b3["result"]["content"][0]["text"]

    async def test_x_search_result_rejects_booleans_and_clamps_wait_secs(
        self, tmp_path: Path
    ) -> None:
        cache = tmp_path / "tokens.json"
        now = int(time.time())
        write_token_file_atomic(
            cache,
            TokenState(
                access_token=make_jwt({"exp": now + 3600}),
                refresh_token="rt_ok",
                expires_at=now + 3600,
            ),
        )
        release_stream = asyncio.Event()
        completed_payload = sample_responses_payload()

        class _HeldSSEStream(httpx.AsyncByteStream):
            async def __aiter__(self):  # type: ignore[no-untyped-def]
                await release_stream.wait()
                done = {"type": "response.completed", "response": completed_payload}
                yield f"event: response.completed\ndata: {json.dumps(done)}\n\n".encode()

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_HeldSSEStream(),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream_http:
            tm = TokenManager(
                cache_path=cache, refresh_token_seed=None, http_client=upstream_http
            )
            xai_client = XAIResponsesClient(token_manager=tm, http_client=upstream_http)
            mcp = create_mcp_server(
                client=xai_client,
                progress_interval_secs=0.0,
                sync_wait_secs=0.06,
            )
            app = create_http_app(mcp=mcp, bearer_token=None)

            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver",
                    follow_redirects=False,
                ) as api,
            ):
                r_start = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={
                        "jsonrpc": "2.0",
                        "id": 30,
                        "method": "tools/call",
                        "params": {"name": "x_search", "arguments": {"query": "clamp test"}},
                    },
                )
                b_start = _parse_mcp_http_body(r_start)
                handoff = b_start["result"].get("structuredContent") or json.loads(
                    b_start["result"]["content"][0]["text"]
                )
                job_id = handoff["job_id"]

                # Boolean wait_secs is rejected strictly (not coerced to 1.0/0.0)
                for bool_val in (True, False):
                    r_bool = await api.post(
                        "/mcp",
                        headers={"Accept": MCP_ACCEPT},
                        json={
                            "jsonrpc": "2.0",
                            "id": 31,
                            "method": "tools/call",
                            "params": {
                                "name": "x_search_result",
                                "arguments": {"job_id": job_id, "wait_secs": bool_val},
                            },
                        },
                    )
                    b_bool = _parse_mcp_http_body(r_bool)
                    assert b_bool["result"]["isError"] is True

                # Oversized wait_secs=90 silently clamps to sync_wait_secs=0.06 and returns running
                t0 = time.monotonic()
                r_clamp = await api.post(
                    "/mcp",
                    headers={"Accept": MCP_ACCEPT},
                    json={
                        "jsonrpc": "2.0",
                        "id": 32,
                        "method": "tools/call",
                        "params": {
                            "name": "x_search_result",
                            "arguments": {"job_id": job_id, "wait_secs": 90},
                        },
                    },
                )
                elapsed = time.monotonic() - t0
                assert elapsed < 1.0
                b_clamp = _parse_mcp_http_body(r_clamp)
                assert b_clamp["result"]["isError"] is False
                still = b_clamp["result"].get("structuredContent") or json.loads(
                    b_clamp["result"]["content"][0]["text"]
                )
                assert still["status"] == "running"
                assert still["job_id"] == job_id

                release_stream.set()

    def test_create_mcp_server_rejects_non_finite_intervals(self) -> None:
        with pytest.raises(ValueError, match="progress_interval_secs"):
            create_mcp_server(progress_interval_secs=float("nan"))
        with pytest.raises(ValueError, match="sync_wait_secs"):
            create_mcp_server(sync_wait_secs=float("inf"))


class TestStdioSmoke:
    def test_stdio_initialize_and_tools_list_smoke(self, tmp_path: Path) -> None:
        env = os.environ.copy()
        env["X_SEARCH_MCP_TOKEN_CACHE"] = str(tmp_path / "nonexistent-tokens.json")
        env.pop("XAI_REFRESH_TOKEN_SEED", None)
        env["X_SEARCH_MCP_TRANSPORT"] = "stdio"

        proc = subprocess.Popen(
            [sys.executable, "-m", "x_search_mcp.cli", "serve", "--transport", "stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            messages = [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "stdio-smoke", "version": "0.1.0"},
                    },
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            ]
            for msg in messages:
                proc.stdin.write(json.dumps(msg) + "\n")
                proc.stdin.flush()

            init_line = proc.stdout.readline()
            list_line = proc.stdout.readline()
            assert init_line, "Expected initialize JSON-RPC response on stdout"
            assert list_line, "Expected tools/list JSON-RPC response on stdout"

            init_resp = json.loads(init_line)
            list_resp = json.loads(list_line)

            assert init_resp["id"] == 1
            assert init_resp["result"]["serverInfo"]["name"] == "x-search-mcp"

            assert list_resp["id"] == 2
            tool_names = sorted(t["name"] for t in list_resp["result"]["tools"])
            assert tool_names == ["x_read_thread", "x_search", "x_search_result"]
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
