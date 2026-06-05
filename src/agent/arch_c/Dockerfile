FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
    duckdb \
    numpy \
    pandas \
    python-dateutil \
    pyyaml \
    requests

WORKDIR /workspace

CMD ["bash"]
