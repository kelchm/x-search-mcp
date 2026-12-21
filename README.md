# x-search-mcp

Read-only MCP server and CLI for searching and reading public X posts via xAI's Responses API (`x_search`) authenticated with an X Subscription OAuth login (`https://auth.x.ai` — no xAI API key required).

## Features

- **Read-only MCP surface**: exposes only `x_search`, `x_read_thread`, and `x_search_result`. No auth, `web_search`, or media-generation tools are registered on the MCP server.
- **Cross-process safe OAuth2 lifecycle**: RFC 8628 device-code login, atomic `0600` token cache writes, `fcntl.flock` cross-process refresh deduplication, hot-reload on file change (no server restart after re-login), proactive refresh within 120s of JWT expiry, and optional `XAI_REFRESH_TOKEN_SEED` bootstrapping.
- **Gateway & Kubernetes ready**: stateless Streamable HTTP (`stateless_http=True`), zero `3xx` redirects on `/mcp`, offline `initialize` / `tools/list`, `GET /healthz` returning `200` even before login, upstream xAI SSE streaming (`stream: true`) with hybrid sync-wait + `x_search_result` async handoff (defeats 60s MCPHub/harness timeouts without extra round trips on fast calls), periodic MCP `notifications/progress` SSE heartbeats, bounded upstream concurrency with adaptive rate-limit cooldown, and upstream auth expiry surfaced as an MCP tool error (`AUTH_EXPIRED: ...`) over HTTP `200` rather than HTTP `401`.

## Quick Start

```bash
uv sync
uv run x-search-mcp login
uv run x-search-mcp status
uv run x-search-mcp search "latest fastmcp release notes" --depth quick
```

Or install globally as a `uv` tool:

```bash
uv tool install .
x-search-mcp login
```

## Deployment Modes

### 1. Direct `stdio` (T3 Code, Claude Code, Codex)

Log in once on your machine so `~/.config/x-search-mcp/tokens.json` exists:

```bash
x-search-mcp login
```

Then configure your MCP client to spawn `x-search-mcp` over `stdio` (the default transport):

```json
{
  "mcpServers": {
    "x-search": {
      "command": "x-search-mcp",
      "args": ["serve", "--transport", "stdio"]
    }
  }
}
```

If running straight from a local checkout without installing globally:

```json
{
  "mcpServers": {
    "x-search": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/x-search-mcp", "x-search-mcp"]
    }
  }
}
```

Multiple concurrent `stdio` harnesses safely share `~/.config/x-search-mcp/tokens.json` via `<token_cache>.lock` and hot-reload fresh logins automatically.

### 2. Local Streamable HTTP

```bash
x-search-mcp serve --transport http --host 127.0.0.1 --port 8000
```

The MCP endpoint is served directly at `http://127.0.0.1:8000/mcp` (no trailing-slash redirect; `/mcp/` returns `404`) and health checks at `http://127.0.0.1:8000/healthz`. Loopback binds (`127.0.0.1`, `localhost`, `::1`) enable Host/Origin DNS-rebinding protection automatically; non-loopback binds (`0.0.0.0`) disable it for reverse proxies and MCPHub.

For standalone HTTP deployments exposed outside a trusted gateway, set `X_SEARCH_MCP_BEARER_TOKEN` to require `Authorization: Bearer <token>` on `/mcp` (leaves `/healthz` open):

```bash
X_SEARCH_MCP_BEARER_TOKEN="your-secret-token" \
  x-search-mcp serve --transport http --host 0.0.0.0 --port 8000
```

### 3. MCPHub / Docker / Kubernetes

Images are published to `ghcr.io/kelchm/x-search-mcp` for `linux/amd64` and `linux/arm64`. The container runs as non-root UID/GID `1000`, defaults to `X_SEARCH_MCP_TRANSPORT=http` on `0.0.0.0:8000`, stores tokens at `/data/tokens.json`, and supports `readOnlyRootFilesystem: true` when `/data` is mounted.

Run with Docker:

```bash
docker run -d --name x-search-mcp \
  --read-only --tmpfs /tmp \
  -p 127.0.0.1:8000:8000 \
  -v x-search-mcp-data:/data \
  ghcr.io/kelchm/x-search-mcp:latest
```

Authenticate a running Kubernetes Deployment with zero SOPS secrets (tokens hot-reload immediately with no pod restart):

```bash
kubectl exec -it deploy/x-search-mcp -- x-search-mcp login
```

Verify status inside the pod:

```bash
kubectl exec deploy/x-search-mcp -- x-search-mcp status
```

#### Optional Declarative Seed (`XAI_REFRESH_TOKEN_SEED`)

If you prefer bootstrapping via a secret instead of interactive `kubectl exec`:

1. Print a seed refresh token on your workstation:
   ```bash
   x-search-mcp login --print-seed
   ```
2. Set `XAI_REFRESH_TOKEN_SEED` on the Deployment with a persistent writable `/data` volume.
3. On first tool call (or whenever `XAI_REFRESH_TOKEN_SEED` changes — tracked via `seed_sha256` in `/data/tokens.json`), the server adopts the seed and persists rotated tokens to `/data/tokens.json` thereafter.

## MCP Tools

### `x_search`

Search public X posts via xAI's Responses API `x_search` tool.

| Parameter | Type | Default | Notes |
| --- | --- | --- | --- |
| `query` | `string` | required | Non-empty search query or question. |
| `depth` | `"quick" \| "standard" \| "deep"` | `"standard"` | `quick`: `grok-4.5` / `low` / 2 turns (≤3 sub-queries); `standard`: `grok-4.5` / `medium` / 3 turns (≤5 sub-queries); `deep`: `grok-4.5` / `high` / 5 turns (≤8 sub-queries). |
| `sort` | `"mixed" \| "top" \| "latest"` | `"mixed"` | Steers `x_keyword_search` mode: `mixed` combines `Top` keyword and semantic/`Latest` discovery when `max_turns >= 2` (or prefers `Top` with 1 turn) to avoid recency-only bias; `top` favors high-engagement posts; `latest` favors chronological updates. |
| `allowed_x_handles` | `list[str] \| null` | `null` | Up to 20 handles (leading `@` stripped). Mutually exclusive with `excluded_x_handles`. |
| `excluded_x_handles` | `list[str] \| null` | `null` | Up to 20 handles (leading `@` stripped). Mutually exclusive with `allowed_x_handles`. |
| `from_date` | `string \| null` | `null` | Strict `YYYY-MM-DD` (inclusive UTC). |
| `to_date` | `string \| null` | `null` | Strict `YYYY-MM-DD` (inclusive UTC; sent as `+1 day` for xAI's exclusive `to_date` bound, with reported posts filtered to the inclusive UTC window). |
| `enable_image_understanding` | `bool` | `false` | Analyze images attached to posts. |
| `enable_video_understanding` | `bool` | `false` | Analyze videos attached to posts. |
| `model` | `string \| null` | `null` | Override model (`grok-4.3`, `grok-4.5`, `grok-4.6`, `grok-4.7`, `grok-4.20-0309-reasoning`, `grok-4.20-0309-non-reasoning`, `grok-4.20-multi-agent-0309`). |
| `max_turns` | `int \| null` | `null` | Override server-side turn budget (`1..12`). |

### `x_read_thread`

Fetch and extract a specific X post along with parent posts, quoted posts, and key replies. Strictly extractive: reports only what the fetched thread (and analyzed media when enabled) explicitly states, without speculating from author bios or outside knowledge. Note: xAI's upstream `x_thread_fetch` does not always expose expanded URLs for `https://t.co/...` links; when unavailable, raw `t.co` links are preserved verbatim rather than fetched server-side.

| Parameter | Type | Default | Notes |
| --- | --- | --- | --- |
| `post_url_or_id` | `string` | required | Full `x.com` / `twitter.com` status URL or numeric status ID. |
| `question` | `string \| null` | `null` | Optional focus question answered strictly from fetched thread text (returns `"Not stated in the fetched thread"` if absent). |
| `enable_image_understanding` | `bool` | `false` | Analyze images in the thread. |
| `enable_video_understanding` | `bool` | `false` | Analyze videos in the thread. |
| `model` | `string \| null` | `null` | Override model (defaults to `grok-4.3`, effort `low`, 2 turns). |

### `x_search_result`

Wait for and retrieve the final result of a long-running `x_search` or `x_read_thread` call that exceeded `X_SEARCH_MCP_SYNC_WAIT_SECS` (default `45s`) and returned `{"status": "running", "job_id": "..."}`. Returns the completed result payload immediately upon completion (or another `running` snapshot with live streamed progress if still running). Safe to poll repeatedly until `X_SEARCH_MCP_JOB_TTL_SECS` expires or capacity eviction (oldest finished jobs are evicted past 128 stored entries). Jobs are stored in process memory, so HTTP deployments using async handoff should run a single replica with `strategy: Recreate` (or sticky routing); set `X_SEARCH_MCP_SYNC_WAIT_SECS=0` for pure multi-replica stateless mode.

| Parameter | Type | Default | Notes |
| --- | --- | --- | --- |
| `job_id` | `string` | required | Job ID returned by an earlier `x_search` or `x_read_thread` handoff. |
| `wait_secs` | `float \| null` | server default (`45`) | Seconds to wait before returning (silently clamped to `X_SEARCH_MCP_SYNC_WAIT_SECS`, typically `45s`; `0` performs a non-blocking check). |

## CLI Reference

```bash
x-search-mcp
x-search-mcp serve [--transport stdio|http] [--host 127.0.0.1] [--port 8000] [--token-file PATH]
x-search-mcp login [--no-open] [--print-seed] [--token-file PATH]
x-search-mcp status [--token-file PATH] [--offline] [--json]
x-search-mcp logout [--token-file PATH]
x-search-mcp search "<query>" [--depth quick|standard|deep] [--sort mixed|top|latest] \
  [--from YYYY-MM-DD] [--to YYYY-MM-DD] [--allow @handle ...] [--exclude @handle ...] \
  [--images] [--videos] [--model MODEL] [--max-turns N] [--json]
```

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `X_SEARCH_MCP_TRANSPORT` | `stdio` | Transport mode (`stdio` or `http`). Container default: `http`. |
| `X_SEARCH_MCP_HOST` | `127.0.0.1` | HTTP bind host. Container default: `0.0.0.0`. |
| `X_SEARCH_MCP_PORT` | `8000` | HTTP bind port. |
| `X_SEARCH_MCP_TOKEN_CACHE` | `$XDG_CONFIG_HOME/x-search-mcp/tokens.json` (or `~/.config/x-search-mcp/tokens.json`) | Path to token cache JSON (`0600`). Container default: `/data/tokens.json`. |
| `XAI_REFRESH_TOKEN_SEED` | unset | Optional declarative refresh token seed (tracked via `seed_sha256` in cache). |
| `XAI_BACKEND` | `api` | Upstream backend: `api` (`https://api.x.ai/v1/responses`) or `proxy` (`https://cli-chat-proxy.grok.com/v1/responses`). |
| `X_SEARCH_MCP_HTTP_TIMEOUT_SECS` | `120` | Read and overall per-attempt deadline in seconds for upstream xAI Responses API requests. |
| `X_SEARCH_MCP_STREAM` | `true` | Enable upstream xAI SSE streaming (`stream: true`); set to `false` to fall back to non-streaming JSON responses. |
| `X_SEARCH_MCP_MAX_CONCURRENT` | `2` | Maximum concurrent upstream xAI requests per server process (serializes bursts to avoid Cloudflare 1015 rate limits). |
| `X_SEARCH_MCP_RATE_LIMIT_COOLDOWN_SECS` | `15` | Adaptive cooldown window in seconds after upstream HTTP 429 or total internal `x_search` 429/1015 failures (`0` disables cooldown). |
| `X_SEARCH_MCP_PROGRESS_INTERVAL_SECS` | `5` | Interval in seconds between MCP `notifications/progress` SSE heartbeats while waiting on xAI (`0` disables heartbeats). |
| `X_SEARCH_MCP_SYNC_WAIT_SECS` | `45` | Synchronous wait deadline in seconds for MCP `x_search` / `x_read_thread` before handing off a `job_id` for `x_search_result` (`0` disables async handoff). |
| `X_SEARCH_MCP_JOB_TTL_SECS` | `900` | Retention TTL in seconds for completed/failed async jobs in memory. |
| `X_SEARCH_MCP_BEARER_TOKEN` | unset | Optional constant-time Bearer token protecting HTTP `/mcp` (disabled when unset). |

## Development

```bash
uv sync
uv run ruff check .
uv run pytest
```
