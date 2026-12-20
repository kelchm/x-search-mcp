"""Unified CLI entrypoint (`x-search-mcp`) with serve, login, status, logout, and search."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import stat
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

from x_search_mcp import __version__
from x_search_mcp.auth import (
    TokenManager,
    decode_jwt_payload,
    read_token_file,
    should_open_browser,
)
from x_search_mcp.client import XAIResponsesClient
from x_search_mcp.config import (
    DEPTH_PRESETS,
    SORT_MODES,
    SUPPORTED_MODELS,
    get_refresh_token_seed,
    get_token_cache_path,
)
from x_search_mcp.errors import AuthExpiredError, XSearchError
from x_search_mcp.server import run_server


def _format_utc(timestamp: int | float | None) -> str:
    if timestamp is None or timestamp <= 0:
        return "unknown"
    return dt.datetime.fromtimestamp(timestamp, tz=dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _format_duration(seconds: float) -> str:
    total = int(abs(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if not parts or (not days and not hours and secs):
        parts.append(f"{secs}s")
    return " ".join(parts)


def _format_reset_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ts = float(value)
        # Handle millisecond epoch timestamps gracefully.
        if ts > 1e12:
            ts /= 1000.0
        return _format_utc(ts)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _summarize_billing(billing: dict[str, Any]) -> dict[str, Any]:
    """Normalize key fields from xAI's ``/v1/billing?format=credits`` payload."""
    account_status = (
        billing.get("accountStatus")
        or billing.get("account_status")
        or billing.get("status")
        or billing.get("subscriptionStatus")
        or billing.get("subscription_status")
        or billing.get("plan")
        or billing.get("tier")
    )

    # Weekly pool usage may be top-level or nested under weeklyPool / credits / pool.
    pool = (
        billing.get("weeklyPool")
        or billing.get("weekly_pool")
        or billing.get("pool")
        or billing.get("credits")
        or {}
    )
    if not isinstance(pool, dict):
        pool = {}

    credit_usage_percent = billing.get("creditUsagePercent")
    if credit_usage_percent is None:
        credit_usage_percent = billing.get("credit_usage_percent")
    if credit_usage_percent is None:
        credit_usage_percent = pool.get("creditUsagePercent")
    if credit_usage_percent is None:
        credit_usage_percent = pool.get("credit_usage_percent")

    reset_raw = (
        billing.get("resetAt")
        or billing.get("reset_at")
        or billing.get("resetTimestamp")
        or billing.get("reset_timestamp")
        or billing.get("nextResetAt")
        or billing.get("next_reset_at")
        or pool.get("resetAt")
        or pool.get("reset_at")
        or pool.get("resetTimestamp")
        or pool.get("reset_timestamp")
    )
    reset_at = _format_reset_timestamp(reset_raw)

    products_raw = (
        billing.get("products")
        or billing.get("productBreakdown")
        or billing.get("product_breakdown")
        or billing.get("perProduct")
        or billing.get("per_product")
        or billing.get("breakdown")
        or pool.get("products")
        or pool.get("breakdown")
    )

    products: list[dict[str, Any]] = []
    if isinstance(products_raw, list):
        for item in products_raw:
            if isinstance(item, dict):
                products.append(item)
    elif isinstance(products_raw, dict):
        for name, item in products_raw.items():
            if isinstance(item, dict):
                products.append({"product": name, **item})
            else:
                products.append({"product": name, "value": item})

    return {
        "account_status": account_status,
        "credit_usage_percent": credit_usage_percent,
        "reset_at": reset_at,
        "products": products,
        "raw": billing,
    }


def cmd_serve(args: argparse.Namespace) -> int:
    token_file = Path(args.token_file) if getattr(args, "token_file", None) else None
    run_server(
        transport=getattr(args, "transport", None),
        host=getattr(args, "host", None),
        port=getattr(args, "port", None),
        token_cache=token_file,
    )
    return 0


async def _run_login(args: argparse.Namespace) -> int:
    cache_path = get_token_cache_path(args.token_file)
    manager = TokenManager(cache_path=cache_path)
    out = sys.stderr if args.print_seed else sys.stdout

    if not args.print_seed:
        try:
            manager.verify_cache_writable()
        except OSError as exc:
            print(
                f"Error: Token cache path {cache_path} is not writable ({exc}). "
                "Fix permissions or pass --token-file / --print-seed.",
                file=sys.stderr,
            )
            return 1

    device_auth = await manager.start_device_flow()
    target_url = device_auth.verification_uri_complete or device_auth.verification_uri

    print("xAI OAuth device login:", file=out)
    if device_auth.verification_uri_complete:
        print(f"  Open URL:  {device_auth.verification_uri_complete}", file=out)
        print(f"  User code: {device_auth.user_code}", file=out)
    else:
        print(f"  Open URL:  {device_auth.verification_uri}", file=out)
        print(f"  User code: {device_auth.user_code}", file=out)

    if should_open_browser(no_open=args.no_open):
        try:
            if webbrowser.open(target_url):
                print("  Opened browser automatically.", file=out)
        except Exception:
            pass

    print("Waiting for authorization in browser...", file=out, flush=True)
    state = await manager.poll_device_token(device_auth)

    if args.print_seed:
        if not state.refresh_token:
            print(
                "Error: Login succeeded but xAI did not return a refresh_token.",
                file=sys.stderr,
            )
            return 1
        print(
            "\nLogin succeeded. Export the refresh token below as XAI_REFRESH_TOKEN_SEED:",
            file=sys.stderr,
        )
        print(state.refresh_token)
        return 0

    await manager.save_tokens(state)
    exp = state.effective_expires_at()
    print(f"\nLogin succeeded. Saved credentials (mode 0600) to {cache_path}")
    print(f"Access token expires at: {_format_utc(exp)}")
    return 0


def cmd_login(args: argparse.Namespace) -> int:
    try:
        return asyncio.run(_run_login(args))
    except KeyboardInterrupt:
        print("\nLogin cancelled.", file=sys.stderr)
        return 130
    except XSearchError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _read_local_cache_status(cache_path: Path, *, now: float) -> tuple[dict[str, Any], str | None]:
    info: dict[str, Any] = {
        "token_file_exists": cache_path.exists(),
        "token_file_mode": None,
        "has_refresh_token": False,
        "has_seed_sha256": False,
        "access_token_expires_at": None,
        "access_token_expires_utc": None,
        "access_token_valid": False,
        "access_token_remaining_secs": None,
        "subject": None,
        "email": None,
    }
    if not info["token_file_exists"]:
        return info, None

    try:
        mode = stat.S_IMODE(cache_path.stat().st_mode)
        info["token_file_mode"] = f"{mode:04o}"
    except OSError:
        pass
    try:
        state = read_token_file(cache_path)
    except AuthExpiredError as exc:
        return info, str(exc)

    if state is not None:
        info["has_refresh_token"] = bool(state.refresh_token)
        info["has_seed_sha256"] = bool(state.seed_sha256)
        exp = state.effective_expires_at()
        if exp > 0:
            remaining = int(exp - now)
            info["access_token_expires_at"] = exp
            info["access_token_expires_utc"] = _format_utc(exp)
            info["access_token_valid"] = remaining > 0
            info["access_token_remaining_secs"] = remaining
        claims = decode_jwt_payload(state.access_token)
        if claims:
            if isinstance(claims.get("sub"), str):
                info["subject"] = claims["sub"]
            if isinstance(claims.get("email"), str):
                info["email"] = claims["email"]
    return info, None


async def _run_status(args: argparse.Namespace) -> int:
    cache_path = get_token_cache_path(args.token_file)
    seed_set = get_refresh_token_seed() is not None
    now = time.time()

    cache_info, cache_error = _read_local_cache_status(cache_path, now=now)
    status_data: dict[str, Any] = {
        "token_file": str(cache_path),
        "refresh_token_seed_configured": seed_set,
        **cache_info,
        "billing": None,
        "billing_error": None,
    }

    if cache_error:
        status_data["cache_error"] = cache_error

    live_auth_failed = False
    if not args.offline and not cache_error and (status_data["token_file_exists"] or seed_set):
        manager = TokenManager(cache_path=cache_path)
        try:
            raw_billing = await manager.fetch_billing_status()
            status_data["billing"] = _summarize_billing(raw_billing)
            # Re-read cache so output reflects any token refresh or seed bootstrap performed above.
            refreshed_info, refreshed_error = _read_local_cache_status(cache_path, now=time.time())
            if not refreshed_error:
                status_data.update(refreshed_info)
        except AuthExpiredError as exc:
            status_data["billing_error"] = str(exc)
            live_auth_failed = True
        except Exception as exc:
            status_data["billing_error"] = str(exc)

    if args.json:
        print(json.dumps(status_data, indent=2))
    else:
        print(f"Token file:   {status_data['token_file']}")
        if cache_error:
            print(f"Cache error:  {cache_error}")
        elif status_data["token_file_exists"]:
            mode_val = status_data["token_file_mode"]
            mode_str = f" (mode {mode_val})" if mode_val else ""
            print(f"File present: yes{mode_str}")
            print(f"Refresh tok:  {'present' if status_data['has_refresh_token'] else 'missing'}")
            if status_data["access_token_expires_utc"]:
                rem = status_data["access_token_remaining_secs"]
                if rem is not None and rem > 0:
                    suffix = f" (valid, {_format_duration(rem)} remaining)"
                elif rem is not None:
                    suffix = f" (expired {_format_duration(rem)} ago)"
                else:
                    suffix = ""
                print(f"Access JWT:   {status_data['access_token_expires_utc']}{suffix}")
            else:
                print("Access JWT:   unknown / missing")
            if status_data["email"]:
                print(f"Account:      {status_data['email']}")
            elif status_data["subject"]:
                print(f"Subject:      {status_data['subject']}")
        else:
            print("File present: no (not logged in)")
            if seed_set:
                print("Env seed:     XAI_REFRESH_TOKEN_SEED is set (will bootstrap on first use)")

        billing = status_data["billing"]
        if billing:
            print("\nLive xAI billing status:")
            if billing["account_status"] is not None:
                print(f"  Account status:       {billing['account_status']}")
            if billing["credit_usage_percent"] is not None:
                print(f"  Weekly pool usage:    {billing['credit_usage_percent']}%")
            if billing["reset_at"] is not None:
                print(f"  Pool reset:           {billing['reset_at']}")
            if billing["products"]:
                print("  Per-product breakdown:")
                for prod in billing["products"]:
                    name = (
                        prod.get("product")
                        or prod.get("name")
                        or prod.get("id")
                        or "unknown"
                    )
                    pct = (
                        prod.get("creditUsagePercent")
                        if prod.get("creditUsagePercent") is not None
                        else prod.get("credit_usage_percent")
                    )
                    if pct is not None:
                        print(f"    - {name}: {pct}%")
                    else:
                        summary = ", ".join(
                            f"{k}={v}" for k, v in prod.items() if k not in ("product", "name")
                        )
                        print(f"    - {name}: {summary or 'n/a'}")
        elif status_data["billing_error"]:
            print(f"\nLive billing check skipped/failed: {status_data['billing_error']}")

    if cache_error or live_auth_failed:
        return 1
    if not status_data["token_file_exists"] and not seed_set:
        return 1
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    return asyncio.run(_run_status(args))


async def _run_logout(args: argparse.Namespace) -> int:
    cache_path = get_token_cache_path(args.token_file)
    manager = TokenManager(cache_path=cache_path)
    result = await manager.revoke_and_clear()

    if not result["existed"]:
        print(f"No token cache found at {cache_path}.")
        return 0

    if result["revoked_refresh_token"] or result["revoked_access_token"]:
        print("Revoked xAI OAuth token(s).")
    for warning in result["warnings"]:
        print(f"Warning: {warning}", file=sys.stderr)
    if result["removed"]:
        print(f"Removed local token cache: {cache_path}")
    return 0


def cmd_logout(args: argparse.Namespace) -> int:
    try:
        return asyncio.run(_run_logout(args))
    except XSearchError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


async def _run_search(args: argparse.Namespace) -> int:
    cache_path = get_token_cache_path(args.token_file)
    manager = TokenManager(cache_path=cache_path)
    client = XAIResponsesClient(token_manager=manager)
    result = await client.x_search(
        query=args.query,
        depth=args.depth,
        sort=args.sort,
        allowed_x_handles=args.allow,
        excluded_x_handles=args.exclude,
        from_date=args.from_date,
        to_date=args.to_date,
        enable_image_understanding=args.images,
        enable_video_understanding=args.videos,
        model=args.model,
        max_turns=args.max_turns,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(result["answer"])
    if result.get("status"):
        details = result.get("incomplete_details")
        suffix = f" ({details})" if details else ""
        print(f"\nWarning: response status={result['status']}{suffix}", file=sys.stderr)
    citations = result.get("citations") or []
    if citations:
        print("\nCitations:")
        for url in citations:
            print(f"  - {url}")

    window = result.get("date_window_utc")
    if window:
        print(
            f"\nDate window (UTC): from={window.get('from') or '*'} "
            f"to={window.get('to_inclusive') or '*'} "
            f"(sent to_date={window.get('to_exclusive_sent') or '*'})"
        )

    usage = result.get("usage") or {}
    warnings = result.get("warnings")
    if isinstance(warnings, list) and warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"- {warning}")

    cost = usage.get("cost_usd_equiv")
    cost_str = f", cost_usd_equiv=${cost:.6f}" if isinstance(cost, (int, float)) else ""
    print(
        f"\n[model={result.get('model')}, x_search_calls={usage.get('x_search_calls')}, "
        f"x_posts_fetched={usage.get('x_posts_fetched')}, "
        f"tokens={usage.get('input_tokens')}/{usage.get('output_tokens')}{cost_str}]"
    )
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    try:
        return asyncio.run(_run_search(args))
    except XSearchError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="x-search-mcp",
        description="Read-only MCP server and CLI for searching public X posts via xAI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    sub = parser.add_subparsers(dest="command", required=False)

    # serve
    p_serve = sub.add_parser(
        "serve",
        help="Start the MCP server (default action when invoked with no subcommand).",
    )
    p_serve.add_argument(
        "--transport",
        choices=("stdio", "http", "streamable-http"),
        default=None,
        help="MCP transport (overrides X_SEARCH_MCP_TRANSPORT; default: stdio).",
    )
    p_serve.add_argument(
        "--host",
        default=None,
        help="HTTP bind host (overrides X_SEARCH_MCP_HOST; default: 127.0.0.1).",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=None,
        help="HTTP bind port (overrides X_SEARCH_MCP_PORT; default: 8000).",
    )
    p_serve.add_argument(
        "--token-file",
        default=None,
        help="Override token cache path (default: X_SEARCH_MCP_TOKEN_CACHE or XDG path).",
    )
    p_serve.set_defaults(func=cmd_serve)

    # login
    p_login = sub.add_parser(
        "login",
        help="Authenticate with xAI via RFC 8628 device-code OAuth.",
    )
    p_login.add_argument(
        "--no-open",
        action="store_true",
        help="Do not automatically open the authorization URL in a browser.",
    )
    p_login.add_argument(
        "--print-seed",
        action="store_true",
        help="Print the refresh token for XAI_REFRESH_TOKEN_SEED instead of writing tokens.json.",
    )
    p_login.add_argument(
        "--token-file",
        default=None,
        help="Override token cache file path.",
    )
    p_login.set_defaults(func=cmd_login)

    # status
    p_status = sub.add_parser(
        "status",
        help="Check local token cache expiry and optional live xAI subscription/quota status.",
    )
    p_status.add_argument(
        "--token-file",
        default=None,
        help="Override token cache file path.",
    )
    p_status.add_argument(
        "--offline",
        action="store_true",
        help="Skip the live billing/quota check against cli-chat-proxy.grok.com.",
    )
    p_status.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON.",
    )
    p_status.set_defaults(func=cmd_status)

    # logout
    p_logout = sub.add_parser(
        "logout",
        help="Revoke cached xAI tokens (best-effort) and remove local token cache.",
    )
    p_logout.add_argument(
        "--token-file",
        default=None,
        help="Override token cache file path.",
    )
    p_logout.set_defaults(func=cmd_logout)

    # search
    p_search = sub.add_parser(
        "search",
        help="Run a one-off X search from the CLI without an MCP client.",
    )
    p_search.add_argument("query", help="Search query or question about public X posts.")
    p_search.add_argument(
        "--depth",
        choices=tuple(DEPTH_PRESETS.keys()),
        default="standard",
        help="Search depth preset (default: standard).",
    )
    p_search.add_argument(
        "--sort",
        choices=SORT_MODES,
        default="mixed",
        help="Search sort preference: mixed (Top + Latest), top, or latest (default: mixed).",
    )
    p_search.add_argument(
        "--from",
        dest="from_date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Inclusive UTC start date (YYYY-MM-DD).",
    )
    p_search.add_argument(
        "--to",
        dest="to_date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Inclusive UTC end date (YYYY-MM-DD).",
    )
    p_search.add_argument(
        "--allow",
        action="extend",
        nargs="+",
        default=None,
        metavar="@handle",
        help="Restrict results to up to 20 X handles (repeatable).",
    )
    p_search.add_argument(
        "--exclude",
        action="extend",
        nargs="+",
        default=None,
        metavar="@handle",
        help="Exclude up to 20 X handles (repeatable).",
    )
    p_search.add_argument(
        "--images",
        action="store_true",
        help="Enable image understanding on returned posts.",
    )
    p_search.add_argument(
        "--videos",
        action="store_true",
        help="Enable video understanding on returned posts.",
    )
    p_search.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default=None,
        help="Optional xAI model override.",
    )
    p_search.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Optional server-side turn budget (1..12).",
    )
    p_search.add_argument(
        "--token-file",
        default=None,
        help="Override token cache file path.",
    )
    p_search.add_argument(
        "--json",
        action="store_true",
        help="Output the full structured JSON result.",
    )
    p_search.set_defaults(func=cmd_search)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command is None:
            return cmd_serve(args)
        return int(args.func(args))
    except (XSearchError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
