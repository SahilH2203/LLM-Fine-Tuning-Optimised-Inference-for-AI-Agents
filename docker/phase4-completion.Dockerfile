# syntax=docker/dockerfile:1.7
ARG PYTHON_IMAGE=python:3.11.9-slim-bookworm
FROM ${PYTHON_IMAGE}

# Triton builds the XGrammar CUDA launcher on its first constrained request.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 libnuma1 gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY requirements/serving.txt /tmp/serving.txt
RUN --mount=type=secret,id=serving_freeze,required=true \
    python -m pip install --only-binary=:all: --no-deps --no-cache-dir \
      -r /tmp/serving.txt -r /run/secrets/serving_freeze \
    && python -m pip check

ENV PYTHONUNBUFFERED=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /workspace
ENTRYPOINT ["python", "-m", "scripts.phase4_completion"]
