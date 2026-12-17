# syntax=docker.io/docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
#
# x-search-mcp — stateless Streamable HTTP MCP server for searching public X posts
# via xAI's Responses API (`x_search`) using an X Subscription OAuth login.
#
# Defaults to HTTP transport on 0.0.0.0:8000 with token cache at /data/tokens.json.
# Compatible with Kubernetes `readOnlyRootFilesystem: true` when /data is mounted.

FROM docker.io/library/python:3.15-slim@sha256:b70a7fb3e60ceaf202ec9643be7d05cfddd334840ec58c54cda64242d743e41d

COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /usr/local/bin/uv

# Non-root user pinned to UID/GID 1000 so bind-mounted /data volumes match typical
# Linux host ownership and Kubernetes runAsNonRoot admission checks pass.
RUN groupadd -g 1000 app && useradd -u 1000 -g 1000 -m -d /home/app app

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:${PATH}"

# Install dependencies first so source-only edits reuse this layer.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

RUN mkdir -p /data && chown 1000:1000 /data
VOLUME ["/data"]

ENV X_SEARCH_MCP_TRANSPORT=http \
    X_SEARCH_MCP_HOST=0.0.0.0 \
    X_SEARCH_MCP_PORT=8000 \
    X_SEARCH_MCP_TOKEN_CACHE=/data/tokens.json \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER 1000:1000
EXPOSE 8000
ENTRYPOINT ["x-search-mcp"]
