# ==============================================================================
# Knowledge Fabric - Multi-Stage Production Dockerfile
# ==============================================================================

# --- Stage 1: Build & Packaging ---
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip wheel setuptools && \
    pip install --no-cache-dir .

# --- Stage 2: Minimal Hardened Runtime ---
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="Knowledge Fabric" \
      org.opencontainers.image.description="MCP-native evidence retrieval platform" \
      org.opencontainers.image.vendor="Knowledge Fabric Contributors" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.modelcontextprotocol.server.name="io.github.invarcore/knowledge-fabric"

# Install minimal runtime dependencies (libpq for postgres, curl for healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create secure non-root system user and group (UID/GID 10001)
RUN groupadd -g 10001 fabric && \
    useradd -u 10001 -g fabric -m -d /home/fabric -s /bin/bash fabric

WORKDIR /app

# Copy virtual environment from builder stage
COPY --from=builder --chown=fabric:fabric /opt/venv /opt/venv

# Copy configuration and runtime assets
COPY --chown=fabric:fabric config ./config
COPY --chown=fabric:fabric db/schema ./db/schema
COPY --chown=fabric:fabric src ./src
COPY --chown=fabric:fabric scripts ./scripts

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER 10001:10001

# Default production entrypoint is the MCP server (stdio).
# Override with `fastmcp run ... --transport sse --host 0.0.0.0 --port 8000` for HTTP/SSE,
# or `knowledge-fabric-ui` for the demo preview console.
ENTRYPOINT ["knowledge-fabric-mcp"]
