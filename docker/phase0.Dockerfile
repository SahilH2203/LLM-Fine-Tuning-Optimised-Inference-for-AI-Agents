FROM python:3.11.9-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 libnuma1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements/serving.txt /tmp/serving.txt
RUN python -m pip install --no-cache-dir -r /tmp/serving.txt && python -m pip check

ENV PYTHONUNBUFFERED=1 NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /workspace
ENTRYPOINT ["python", "-m", "scripts.phase0"]
