"""Input validation and request normalization for x-search-mcp."""

from __future__ import annotations

import datetime as dt
import re
import urllib.parse
from dataclasses import dataclass

from x_search_mcp.config import (
    DEPTH_PRESETS,
    MAX_MAX_TURNS,
    MAX_X_HANDLES,
    MIN_MAX_TURNS,
    MODEL_SPECS,
    SORT_MODES,
    SUPPORTED_MODELS,
    DepthPreset,
    SortMode,
)
from x_search_mcp.errors import ValidationError

HANDLE_RE = re.compile(r"^[A-Za-z0-9_]{1,15}$")
ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
STATUS_ID_RE = re.compile(r"^[1-9][0-9]{0,24}$")
STATUS_HOSTS = frozenset(
    {
        "x.com",
        "www.x.com",
        "mobile.x.com",
        "twitter.com",
        "www.twitter.com",
        "mobile.twitter.com",
    }
)


@dataclass(frozen=True)
class DateWindow:
    """Normalized UTC date window with inclusive-to-exclusive conversion for xAI."""

    from_date: str | None
    to_inclusive: str | None
    to_exclusive_sent: str | None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "from": self.from_date,
            "to_inclusive": self.to_inclusive,
            "to_exclusive_sent": self.to_exclusive_sent,
        }


@dataclass(frozen=True)
class ParsedPostRef:
    """Validated reference to a single X status post."""

    status_id: str
    author_handle: str | None
    canonical_url: str


@dataclass(frozen=True)
class ResolvedModelConfig:
    """Validated model, reasoning effort, turn budget, and sub-query budget."""

    model: str
    reasoning_effort: str | None
    max_turns: int
    max_sub_queries: int


def validate_query(query: str) -> str:
    """Ensure search query is a non-empty string."""
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("query must be a non-empty string.")
    return query.strip()


def _normalize_handle_list(handles: list[str] | None, *, field_name: str) -> list[str] | None:
    if handles is None:
        return None
    if not isinstance(handles, list):
        raise ValidationError(f"{field_name} must be a list of strings.")
    if len(handles) == 0:
        return None
    if len(handles) > MAX_X_HANDLES:
        raise ValidationError(
            f"{field_name} accepts at most {MAX_X_HANDLES} handles (got {len(handles)})."
        )

    normalized: list[str] = []
    seen_lower: set[str] = set()
    for raw in handles:
        if not isinstance(raw, str):
            raise ValidationError(f"Each entry in {field_name} must be a string (got {raw!r}).")
        cleaned = raw.strip()
        if cleaned.startswith("@"):
            cleaned = cleaned[1:]
        if not HANDLE_RE.match(cleaned):
            raise ValidationError(
                f"Invalid X handle {raw!r} in {field_name}: expected 1-15 ASCII letters, "
                "digits, or underscores (optional single leading '@')."
            )
        lowered = cleaned.lower()
        if lowered not in seen_lower:
            seen_lower.add(lowered)
            normalized.append(cleaned)
    return normalized


def validate_handles(
    allowed_x_handles: list[str] | None,
    excluded_x_handles: list[str] | None,
) -> tuple[list[str] | None, list[str] | None]:
    """Validate and normalize allowed/excluded X handle lists."""
    allowed = _normalize_handle_list(allowed_x_handles, field_name="allowed_x_handles")
    excluded = _normalize_handle_list(excluded_x_handles, field_name="excluded_x_handles")
    if allowed and excluded:
        raise ValidationError(
            "Cannot specify both allowed_x_handles and excluded_x_handles in the same query."
        )
    return allowed, excluded


def _parse_iso_date(raw: str, *, field_name: str) -> dt.date:
    if not isinstance(raw, str) or not ISO_DATE_RE.match(raw):
        raise ValidationError(f"{field_name} must be a strict YYYY-MM-DD date (got {raw!r}).")
    try:
        return dt.date.fromisoformat(raw)
    except ValueError as exc:
        raise ValidationError(f"{field_name} is not a valid calendar date: {raw!r}.") from exc


def validate_date_range(
    from_date: str | None,
    to_date: str | None,
) -> DateWindow | None:
    """Validate strict YYYY-MM-DD dates and convert inclusive ``to_date`` to ``+1 day``."""
    from_d = _parse_iso_date(from_date, field_name="from_date") if from_date is not None else None
    to_d = _parse_iso_date(to_date, field_name="to_date") if to_date is not None else None

    if from_d is not None and to_d is not None and from_d > to_d:
        raise ValidationError(
            f"from_date ({from_d.isoformat()}) must be on or before "
            f"to_date ({to_d.isoformat()})."
        )

    if from_d is None and to_d is None:
        return None

    to_exclusive_sent: str | None = None
    if to_d is not None:
        try:
            to_exclusive_sent = (to_d + dt.timedelta(days=1)).isoformat()
        except OverflowError as exc:
            raise ValidationError(
                f"to_date ({to_d.isoformat()}) cannot be incremented by one day."
            ) from exc

    return DateWindow(
        from_date=from_d.isoformat() if from_d is not None else None,
        to_inclusive=to_d.isoformat() if to_d is not None else None,
        to_exclusive_sent=to_exclusive_sent,
    )


def parse_post_url_or_id(post_url_or_id: str) -> ParsedPostRef:
    """Extract and validate a numeric X status ID from a status URL or bare ID."""
    if not isinstance(post_url_or_id, str) or not post_url_or_id.strip():
        raise ValidationError("post_url_or_id must be a non-empty X status URL or numeric ID.")

    raw = post_url_or_id.strip()

    # Bare numeric status ID (positive integer, no leading zeros)
    if STATUS_ID_RE.match(raw):
        return ParsedPostRef(
            status_id=raw,
            author_handle=None,
            canonical_url=f"https://x.com/i/status/{raw}",
        )

    try:
        parsed = urllib.parse.urlsplit(raw)
    except ValueError as exc:
        raise ValidationError(
            f"Invalid post_url_or_id {raw!r}: malformed URL ({exc})."
        ) from exc
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValidationError(
            f"Invalid post_url_or_id {raw!r}: provide a numeric status ID or an "
            "https://x.com/.../status/<id> URL."
        )

    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in STATUS_HOSTS:
        raise ValidationError(
            f"Unsupported host {host!r} in post_url_or_id: expected x.com or twitter.com."
        )

    segments = [seg for seg in parsed.path.split("/") if seg]
    author_handle: str | None = None
    status_id: str | None = None

    # Supported paths:
    #   /<handle>/status/<id>[/...]
    #   /<handle>/statuses/<id>[/...]
    #   /i/status/<id>[/...]
    #   /i/statuses/<id>[/...]
    #   /i/web/status/<id>[/...]
    #   /i/web/statuses/<id>[/...]
    if (
        len(segments) >= 4
        and segments[0].lower() == "i"
        and segments[1].lower() == "web"
        and segments[2].lower() in ("status", "statuses")
    ):
        status_id = segments[3]
    elif len(segments) >= 3 and segments[1].lower() in ("status", "statuses"):
        candidate_handle = segments[0]
        if candidate_handle.lower() != "i":
            if not HANDLE_RE.match(candidate_handle):
                raise ValidationError(
                    f"Invalid handle {candidate_handle!r} in X status URL {raw!r}."
                )
            author_handle = candidate_handle
        status_id = segments[2]

    if not status_id or not STATUS_ID_RE.match(status_id):
        raise ValidationError(
            f"Could not extract a valid numeric status ID from URL {raw!r}."
        )

    canonical_url = (
        f"https://x.com/{author_handle}/status/{status_id}"
        if author_handle
        else f"https://x.com/i/status/{status_id}"
    )
    return ParsedPostRef(
        status_id=status_id,
        author_handle=author_handle,
        canonical_url=canonical_url,
    )


def resolve_depth_preset(depth: str) -> DepthPreset:
    """Look up a search depth preset ('quick', 'standard', or 'deep')."""
    if not isinstance(depth, str) or depth not in DEPTH_PRESETS:
        valid = ", ".join(DEPTH_PRESETS.keys())
        raise ValidationError(f"Invalid depth {depth!r}: expected one of {valid}.")
    return DEPTH_PRESETS[depth]


def validate_sort_mode(sort: str) -> SortMode:
    """Validate search sort preference ('mixed', 'top', or 'latest')."""
    if not isinstance(sort, str) or sort not in SORT_MODES:
        valid = ", ".join(SORT_MODES)
        raise ValidationError(f"Invalid sort {sort!r}: expected one of {valid}.")
    return sort  # type: ignore[return-value]


def resolve_model_config(
    *,
    preset: DepthPreset,
    model: str | None = None,
    max_turns: int | None = None,
    reasoning_effort: str | None = None,
) -> ResolvedModelConfig:
    """Resolve and validate model, reasoning.effort, and max_turns."""
    if model is not None:
        if not isinstance(model, str) or not model.strip():
            raise ValidationError("model must be a non-empty string when provided.")
        resolved_model = model.strip()
        if resolved_model not in MODEL_SPECS:
            raise ValidationError(
                f"Unsupported model {resolved_model!r}. Supported models: "
                f"{', '.join(SUPPORTED_MODELS)}."
            )
    else:
        resolved_model = preset.model

    if max_turns is not None:
        if isinstance(max_turns, bool) or not isinstance(max_turns, int):
            raise ValidationError(f"max_turns must be an integer (got {max_turns!r}).")
        if not (MIN_MAX_TURNS <= max_turns <= MAX_MAX_TURNS):
            raise ValidationError(
                f"max_turns must be between {MIN_MAX_TURNS} and {MAX_MAX_TURNS} "
                f"(got {max_turns})."
            )
        resolved_turns = max_turns
        resolved_sub_queries = (
            preset.max_sub_queries
            if max_turns == preset.max_turns
            else min(max(max_turns * 2, 2), 12)
        )
    else:
        resolved_turns = preset.max_turns
        resolved_sub_queries = preset.max_sub_queries

    spec = MODEL_SPECS[resolved_model]
    if reasoning_effort is not None:
        if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
            raise ValidationError("reasoning_effort must be a non-empty string when provided.")
        effort = reasoning_effort.strip()
        if not spec.supports_reasoning:
            raise ValidationError(
                f"Model {resolved_model!r} is non-reasoning and does not accept "
                f"reasoning.effort={effort!r}."
            )
        if not spec.allowed_efforts:
            raise ValidationError(
                f"Model {resolved_model!r} does not accept reasoning.effort={effort!r}."
            )
        if effort not in spec.allowed_efforts:
            raise ValidationError(
                f"Model {resolved_model!r} rejects reasoning.effort={effort!r}. "
                f"Allowed values: {', '.join(spec.allowed_efforts)}."
            )
        resolved_effort: str | None = effort
    elif not spec.supports_reasoning or not spec.allowed_efforts:
        resolved_effort = None
    else:
        if preset.reasoning_effort not in spec.allowed_efforts:
            raise ValidationError(
                f"Preset reasoning.effort={preset.reasoning_effort!r} is not supported "
                f"by model {resolved_model!r}."
            )
        resolved_effort = preset.reasoning_effort

    return ResolvedModelConfig(
        model=resolved_model,
        reasoning_effort=resolved_effort,
        max_turns=resolved_turns,
        max_sub_queries=resolved_sub_queries,
    )
