FROM --platform=$BUILDPLATFORM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 AS builder

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONFAULTHANDLER=1 \
    PYTHONHASHSEED=random \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/root/.local/bin:$PATH"

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev python3-pip \
    ffmpeg libsm6 libxext6 \
    curl && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

# Install uv and create virtual environment
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    uv venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH"

# Create directories
RUN mkdir /code
WORKDIR /code
COPY pyproject.toml .

# Install dependencies using uv
RUN uv pip install -e "." \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu118 \
    --index-strategy unsafe-best-match && \
    rm -rf /root/.cache/pip/* /root/.cache/uv/*


FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 AS runtime

ENV PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    TRAPPERAI_LOG_LEVEL=info

# Install runtime dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    python3 \
    ffmpeg libsm6 libxext6 && \
    rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

RUN mkdir /code && mkdir /model_cache && \
    chown -R 1000:1000 /model_cache

# Create matplotlib config directory with proper permissions
RUN mkdir -p /.config/matplotlib && \
    chown -R 1000:1000 /.config/matplotlib

ENV MPLCONFIGDIR=/.config/matplotlib

WORKDIR /code
COPY . .

CMD ["./bin/worker.sh"]
