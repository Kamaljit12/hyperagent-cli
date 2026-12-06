FROM python:3.11-slim

# Install system deps: git, ripgrep, Node.js (for npm test), curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ripgrep \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y nodejs \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (cached layer)
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

# Copy source
COPY agent_service/ ./agent_service/

# Create workspace and cache dirs
RUN mkdir -p /workspaces /repo-cache

# Non-root user for security
RUN useradd -m -u 1000 agent && \
    chown -R agent:agent /app /workspaces /repo-cache
USER agent

EXPOSE 8000

CMD ["uvicorn", "agent_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
