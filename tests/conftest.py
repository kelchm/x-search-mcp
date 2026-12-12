"""Shared test helpers and offline fixtures for x-search-mcp."""

from __future__ import annotations

import base64
import json
from typing import Any


def make_jwt(claims: dict[str, Any]) -> str:
    """Create a synthetic unsigned JWT string with the given payload claims."""
    header = base64.urlsafe_b64encode(
        json.dumps({"alg": "RS256", "typ": "JWT"}).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    payload = base64.urlsafe_b64encode(
        json.dumps(claims).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    return f"{header}.{payload}.signature"


def sample_responses_payload() -> dict[str, Any]:
    """Return a realistic xAI Responses API JSON payload with annotations and usage."""
    return {
        "id": "resp_123",
        "status": "completed",
        "model": "grok-4.3",
        "output": [
            {
                "type": "custom_tool_call",
                "name": "x_keyword_search",
                "input": '{"query": "fastmcp release"}',
            },
            {
                "type": "custom_tool_call",
                "name": "x_user_search",
                "input": '{"query": "fastmcp"}',
            },
            {
                "type": "custom_tool_call",
                "name": "x_thread_fetch",
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Firsthand update from @alice (2026-05-01 14:00 UTC).",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://x.com/alice/status/111",
                            },
                            {
                                "type": "url_citation",
                                "url": "https://x.com/bob/status/222",
                            },
                            {
                                "type": "url_citation",
                                "url": "https://x.com/alice/status/111",
                            },
                        ],
                    },
                    {
                        "type": "text",
                        "text": " Follow-up confirmed by @bob.",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://x.com/carol/status/333",
                            }
                        ],
                    },
                ],
            },
        ],
        "citations": [
            "https://x.com/bob/status/222",
            {"url": "https://x.com/dave/status/444"},
            "https://x.com/alice/status/111",
        ],
        "usage": {
            "input_tokens": 1200,
            "input_tokens_details": {"cached_tokens": 350},
            "output_tokens": 420,
            "output_tokens_details": {"reasoning_tokens": 180},
            "server_side_tool_usage_details": {
                "x_search_calls": 3,
                "x_posts_fetched": 9,
                "x_users_fetched": 1,
            },
            "cost_in_usd_ticks": 12345678,
        },
    }
