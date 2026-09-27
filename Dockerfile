FROM python:3.12-slim@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9 AS builder

ARG JULIA_MODEL_REVISION=a85b127321d580d65176c89ced8273f305745d85
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN python -m venv "$VIRTUAL_ENV" \
    && pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.0'

COPY requirements.runtime.txt /tmp/requirements.runtime.txt
RUN pip install -r /tmp/requirements.runtime.txt

RUN mkdir -p /opt/julia/Julia-1 \
    && python -c "from huggingface_hub import snapshot_download; snapshot_download('SupersonicLabs/Julia-1', revision='${JULIA_MODEL_REVISION}', local_dir='/opt/julia/Julia-1', allow_patterns=['config.json', 'inference-policy.json', 'julia_config.json', 'encoder/config.json', 'julia/**', 'pyproject.toml', 'tokenizer/**'])" \
    && pip install --no-deps --no-build-isolation /opt/julia/Julia-1 \
    && test ! -e /opt/julia/Julia-1/model.safetensors

FROM python:3.12-slim@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9 AS api

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    JULIA_MODEL_PATH=/models/Julia-1

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/julia/Julia-1 /opt/julia/Julia-1
COPY julia_systemone_api /app/julia_systemone_api
COPY README.md /app/README.md

USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["uvicorn", "julia_systemone_api.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
