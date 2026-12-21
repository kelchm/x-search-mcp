"""Unit tests for date normalization, handle validation, URL parsing, and model presets."""

from __future__ import annotations

import pytest

from x_search_mcp.config import (
    READ_THREAD_PRESET,
    SUPPORTED_MODELS,
    get_http_timeout_secs,
    get_job_ttl_secs,
    get_max_concurrent_requests,
    get_progress_interval_secs,
    get_rate_limit_cooldown_secs,
    get_stream_enabled,
    get_sync_wait_secs,
)
from x_search_mcp.errors import ValidationError
from x_search_mcp.validation import (
    parse_post_url_or_id,
    resolve_depth_preset,
    resolve_model_config,
    validate_date_range,
    validate_handles,
    validate_query,
    validate_sort_mode,
)


class TestQueryValidation:
    def test_valid_query_trimmed(self) -> None:
        assert validate_query("  hello world  ") == "hello world"

    @pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
    def test_empty_query_rejected(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            validate_query(bad)


class TestDateNormalization:
    def test_both_dates_inclusive_to_exclusive_plus_one(self) -> None:
        window = validate_date_range("2026-05-01", "2026-05-10")
        assert window is not None
        assert window.from_date == "2026-05-01"
        assert window.to_inclusive == "2026-05-10"
        assert window.to_exclusive_sent == "2026-05-11"
        assert window.to_dict() == {
            "from": "2026-05-01",
            "to_inclusive": "2026-05-10",
            "to_exclusive_sent": "2026-05-11",
        }

    def test_single_day_range(self) -> None:
        window = validate_date_range("2026-05-01", "2026-05-01")
        assert window is not None
        assert window.from_date == "2026-05-01"
        assert window.to_inclusive == "2026-05-01"
        assert window.to_exclusive_sent == "2026-05-02"

    def test_year_and_leap_day_rollover(self) -> None:
        w1 = validate_date_range(None, "2026-12-31")
        assert w1 is not None
        assert w1.from_date is None
        assert w1.to_exclusive_sent == "2027-01-01"

        w2 = validate_date_range("2028-02-28", "2028-02-28")
        assert w2 is not None
        assert w2.to_exclusive_sent == "2028-02-29"

    def test_from_only_and_neither(self) -> None:
        assert validate_date_range(None, None) is None
        w = validate_date_range("2026-06-01", None)
        assert w is not None
        assert w.to_dict() == {
            "from": "2026-06-01",
            "to_inclusive": None,
            "to_exclusive_sent": None,
        }

    @pytest.mark.parametrize(
        ("from_d", "to_d"),
        [
            ("2026-05-10", "2026-05-09"),  # inverted
            ("2026-5-1", None),  # non-padded
            (None, "2026-02-30"),  # invalid calendar day
            ("2026-05-01T00:00:00Z", None),  # timestamp instead of date
            ("not-a-date", None),
            (None, "9999-12-31"),  # +1 day overflow
            ("\u0662\u0660\u0662\u0666-\u0660\u0665-\u0660\u0661", None),  # Unicode digits
        ],
    )
    def test_invalid_or_inverted_dates_rejected(
        self, from_d: str | None, to_d: str | None
    ) -> None:
        with pytest.raises(ValidationError):
            validate_date_range(from_d, to_d)


class TestHandleValidation:
    def test_at_stripping_and_case_insensitive_dedup(self) -> None:
        allowed, excluded = validate_handles(["@Alice_1", "alice_1", " @Bob "], None)
        assert allowed == ["Alice_1", "Bob"]
        assert excluded is None

    def test_exactly_twenty_handles_allowed(self) -> None:
        handles = [f"@user_{i}" for i in range(20)]
        allowed, excluded = validate_handles(handles, None)
        assert allowed is not None and len(allowed) == 20
        assert excluded is None

    def test_more_than_twenty_handles_rejected(self) -> None:
        handles = [f"user_{i}" for i in range(21)]
        with pytest.raises(ValidationError, match="at most 20"):
            validate_handles(handles, None)
        with pytest.raises(ValidationError, match="at most 20"):
            validate_handles(None, handles)

    def test_mutual_exclusion_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Cannot specify both"):
            validate_handles(["@alice"], ["@bob"])

    def test_empty_lists_normalize_to_none(self) -> None:
        assert validate_handles([], []) == (None, None)

    @pytest.mark.parametrize(
        "bad_handle",
        ["", "@", "@@alice", "bad-dash", "has space", "a" * 16, "user.name"],
    )
    def test_invalid_handle_format_rejected(self, bad_handle: str) -> None:
        with pytest.raises(ValidationError):
            validate_handles([bad_handle], None)


class TestPostUrlParsing:
    @pytest.mark.parametrize(
        ("raw", "expected_id", "expected_handle", "expected_url"),
        [
            ("1890123456789012345", "1890123456789012345", None, "https://x.com/i/status/1890123456789012345"),
            (
                "https://x.com/karpathy/status/1890123456789012345",
                "1890123456789012345",
                "karpathy",
                "https://x.com/karpathy/status/1890123456789012345",
            ),
            (
                "https://twitter.com/OpenAI/status/123456789?s=20&t=abc",
                "123456789",
                "OpenAI",
                "https://x.com/OpenAI/status/123456789",
            ),
            (
                "https://mobile.twitter.com/alice_1/statuses/987654321/photo/1",
                "987654321",
                "alice_1",
                "https://x.com/alice_1/status/987654321",
            ),
            (
                "https://www.x.com/i/web/status/555666777",
                "555666777",
                None,
                "https://x.com/i/status/555666777",
            ),
            (
                "https://x.com/i/status/555666777/",
                "555666777",
                None,
                "https://x.com/i/status/555666777",
            ),
        ],
    )
    def test_valid_post_refs(
        self, raw: str, expected_id: str, expected_handle: str | None, expected_url: str
    ) -> None:
        parsed = parse_post_url_or_id(raw)
        assert parsed.status_id == expected_id
        assert parsed.author_handle == expected_handle
        assert parsed.canonical_url == expected_url

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "   ",
            "0",
            "0001",
            "https://x.com/alice/status/0001",
            "not-a-number",
            "https://example.com/alice/status/123456",
            "https://x.com/alice",
            "https://x.com/alice/status/notnumeric",
            "javascript:alert(1)",
            "https://evilx.com/alice/status/123",
            "\u0661\u0662\u0663\u0664\u0665\u0666",  # non-ASCII Unicode digits
            "https://[::1/alice/status/123",  # malformed URL bracket
        ],
    )
    def test_invalid_post_refs_rejected(self, bad: str) -> None:
        with pytest.raises(ValidationError):
            parse_post_url_or_id(bad)


class TestModelAndDepthResolution:
    @pytest.mark.parametrize(
        ("depth", "expected_model", "expected_effort", "expected_turns", "expected_sub_queries"),
        [
            ("quick", "grok-4.5", "low", 2, 3),
            ("standard", "grok-4.5", "medium", 3, 5),
            ("deep", "grok-4.5", "high", 5, 8),
        ],
    )
    def test_depth_presets(
        self,
        depth: str,
        expected_model: str,
        expected_effort: str,
        expected_turns: int,
        expected_sub_queries: int,
    ) -> None:
        preset = resolve_depth_preset(depth)
        resolved = resolve_model_config(preset=preset)
        assert resolved.model == expected_model
        assert resolved.reasoning_effort == expected_effort
        assert resolved.max_turns == expected_turns
        assert resolved.max_sub_queries == expected_sub_queries

    def test_max_turns_override_scales_sub_query_budget(self) -> None:
        preset = resolve_depth_preset("standard")
        assert resolve_model_config(preset=preset, max_turns=1).max_sub_queries == 2
        assert resolve_model_config(preset=preset, max_turns=3).max_sub_queries == 5
        assert resolve_model_config(preset=preset, max_turns=4).max_sub_queries == 8
        assert resolve_model_config(preset=preset, max_turns=10).max_sub_queries == 12

    def test_all_supported_models_resolve(self) -> None:
        preset = resolve_depth_preset("standard")
        for model_id in SUPPORTED_MODELS:
            cfg = resolve_model_config(preset=preset, model=model_id)
            assert cfg.model == model_id
            if model_id in ("grok-4.20-0309-non-reasoning", "grok-4.20-0309-reasoning"):
                assert cfg.reasoning_effort is None
            else:
                assert cfg.reasoning_effort == "medium"

    @pytest.mark.parametrize("model_id", ["grok-4.5", "grok-4.6", "grok-4.7"])
    def test_models_reject_none_reasoning_effort(self, model_id: str) -> None:
        preset = resolve_depth_preset("standard")
        with pytest.raises(ValidationError, match=r"rejects reasoning\.effort='none'"):
            resolve_model_config(preset=preset, model=model_id, reasoning_effort="none")

    def test_grok_4_3_allows_none_effort(self) -> None:
        preset = resolve_depth_preset("quick")
        cfg = resolve_model_config(preset=preset, model="grok-4.3", reasoning_effort="none")
        assert cfg.reasoning_effort == "none"

    @pytest.mark.parametrize(
        "model_id",
        ["grok-4.6", "grok-4.7", "grok-4.20-multi-agent-0309"],
    )
    def test_models_supporting_xhigh_effort(self, model_id: str) -> None:
        preset = resolve_depth_preset("deep")
        cfg = resolve_model_config(preset=preset, model=model_id, reasoning_effort="xhigh")
        assert cfg.reasoning_effort == "xhigh"

    def test_grok_4_20_reasoning_omits_effort_by_default_and_rejects_explicit(self) -> None:
        preset = resolve_depth_preset("standard")
        cfg = resolve_model_config(preset=preset, model="grok-4.20-0309-reasoning")
        assert cfg.reasoning_effort is None
        with pytest.raises(ValidationError, match=r"does not accept reasoning\.effort='high'"):
            resolve_model_config(
                preset=preset,
                model="grok-4.20-0309-reasoning",
                reasoning_effort="high",
            )

    def test_non_reasoning_model_omits_effort_by_default_and_rejects_explicit(self) -> None:
        cfg = resolve_model_config(
            preset=READ_THREAD_PRESET, model="grok-4.20-0309-non-reasoning"
        )
        assert cfg.reasoning_effort is None
        with pytest.raises(ValidationError, match="non-reasoning"):
            resolve_model_config(
                preset=READ_THREAD_PRESET,
                model="grok-4.20-0309-non-reasoning",
                reasoning_effort="low",
            )

    def test_invalid_model_depth_and_max_turns_rejected(self) -> None:
        with pytest.raises(ValidationError):
            resolve_depth_preset("ultra")
        preset = resolve_depth_preset("standard")
        with pytest.raises(ValidationError, match="Unsupported model"):
            resolve_model_config(preset=preset, model="gpt-5")
        with pytest.raises(ValidationError, match="max_turns"):
            resolve_model_config(preset=preset, max_turns=0)
        with pytest.raises(ValidationError, match="max_turns"):
            resolve_model_config(preset=preset, max_turns=13)
        with pytest.raises(ValidationError, match="max_turns"):
            resolve_model_config(preset=preset, max_turns=True)  # type: ignore[arg-type]

    @pytest.mark.parametrize("sort", ["mixed", "top", "latest"])
    def test_valid_sort_modes(self, sort: str) -> None:
        assert validate_sort_mode(sort) == sort

    @pytest.mark.parametrize("bad_sort", ["", "recent", "Top", "popular"])
    def test_invalid_sort_modes_rejected(self, bad_sort: str) -> None:
        with pytest.raises(ValidationError, match="Invalid sort"):
            validate_sort_mode(bad_sort)


class TestRuntimeEnvConfig:
    def test_concurrency_cooldown_and_progress_env_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("X_SEARCH_MCP_MAX_CONCURRENT", raising=False)
        monkeypatch.delenv("X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS", raising=False)
        monkeypatch.delenv("X_SEARCH_MCP_PROGRESS_INTERVAL_SECS", raising=False)
        assert get_max_concurrent_requests() == 2
        assert get_rate_limit_cooldown_secs() == 15.0
        assert get_progress_interval_secs() == 5.0

        monkeypatch.setenv("X_SEARCH_MCP_MAX_CONCURRENT", "4")
        monkeypatch.setenv("X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS", "0")
        monkeypatch.setenv("X_SEARCH_MCP_PROGRESS_INTERVAL_SECS", "0")
        assert get_max_concurrent_requests() == 4
        assert get_rate_limit_cooldown_secs() == 0.0
        assert get_progress_interval_secs() == 0.0

        monkeypatch.setenv("X_SEARCH_MCP_MAX_CONCURRENT", "0")
        with pytest.raises(ValueError, match="X_SEARCH_MCP_MAX_CONCURRENT"):
            get_max_concurrent_requests()
        monkeypatch.setenv("X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS", "-1")
        with pytest.raises(ValueError, match="X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS"):
            get_rate_limit_cooldown_secs()
        monkeypatch.setenv("X_SEARCH_MCP_PROGRESS_INTERVAL_SECS", "abc")
        with pytest.raises(ValueError, match="X_SEARCH_MCP_PROGRESS_INTERVAL_SECS"):
            get_progress_interval_secs()

        # Sync wait & job TTL defaults + non-finite float rejection across all float env vars
        monkeypatch.delenv("X_SEARCH_MCP_SYNC_WAIT_SECS", raising=False)
        monkeypatch.delenv("X_SEARCH_MCP_JOB_TTL_SECS", raising=False)
        assert get_sync_wait_secs() == 45.0
        assert get_job_ttl_secs() == 900.0

        monkeypatch.setenv("X_SEARCH_MCP_SYNC_WAIT_SECS", "0")
        assert get_sync_wait_secs() == 0.0

        for bad in ("inf", "-inf", "nan", "1e309"):
            monkeypatch.setenv("X_SEARCH_MCP_HTTP_TIMEOUT_SECS", bad)
            with pytest.raises(ValueError, match="X_SEARCH_MCP_HTTP_TIMEOUT_SECS"):
                get_http_timeout_secs()
            monkeypatch.setenv("X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS", bad)
            with pytest.raises(ValueError, match="X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS"):
                get_rate_limit_cooldown_secs()
            monkeypatch.setenv("X_SEARCH_MCP_PROGRESS_INTERVAL_SECS", bad)
            with pytest.raises(ValueError, match="X_SEARCH_MCP_PROGRESS_INTERVAL_SECS"):
                get_progress_interval_secs()
            monkeypatch.setenv("X_SEARCH_MCP_SYNC_WAIT_SECS", bad)
            with pytest.raises(ValueError, match="X_SEARCH_MCP_SYNC_WAIT_SECS"):
                get_sync_wait_secs()
            monkeypatch.setenv("X_SEARCH_MCP_JOB_TTL_SECS", bad)
            with pytest.raises(ValueError, match="X_SEARCH_MCP_JOB_TTL_SECS"):
                get_job_ttl_secs()

    def test_stream_enabled_env_validation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("X_SEARCH_MCP_STREAM", raising=False)
        assert get_stream_enabled() is True

        for truthy in ("true", "TRUE", "1", "yes", "on"):
            monkeypatch.setenv("X_SEARCH_MCP_STREAM", truthy)
            assert get_stream_enabled() is True

        for falsy in ("false", "FALSE", "0", "no", "off"):
            monkeypatch.setenv("X_SEARCH_MCP_STREAM", falsy)
            assert get_stream_enabled() is False

        monkeypatch.setenv("X_SEARCH_MCP_STREAM", "maybe")
        with pytest.raises(ValueError, match="X_SEARCH_MCP_STREAM"):
            get_stream_enabled()
