# PitGraph AI - Docker Image with UV
FROM python:3.13-slim

# Set working directory
WORKDIR /app

# Install system dependencies including uv
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh

# Add uv to PATH
ENV PATH="/root/.cargo/bin:$PATH"

# Copy project files
COPY pyproject.toml .
COPY . .

# Install dependencies with uv
RUN uv pip install --system -r pyproject.toml

# Create necessary directories
RUN mkdir -p logs models results

# Expose ports
EXPOSE 8000 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Use startup script as entrypoint
ENTRYPOINT ["/app/startup.sh"]
