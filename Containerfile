# syntax=docker/dockerfile:1
#
# ATS-Check (F1.4) — imagem mínima e offline, multi-stage.
# Build:  podman build -t ats-check -f Containerfile .
# Run:    podman run --rm --network=none -v ./data:/app/data -v ./config:/app/config ats-check ...
#
# O build precisa de rede apenas para baixar a base e os pacotes uma vez; a
# execução é 100% offline (--network=none) e não deixa processos residentes.

FROM docker.io/library/python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

# Só metadados e código-fonte entram no contexto de build (dados ficam no volume).
COPY pyproject.toml ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip==26.2.2 \
    && /opt/venv/bin/pip install ./

FROM docker.io/library/python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    HOME=/home/ats

# Usuário não-root fixo (10001:10001); nada de root, systemd ou cron na imagem.
RUN groupadd --system --gid 10001 ats \
    && useradd --system --uid 10001 --gid 10001 \
        --create-home --home-dir /home/ats --shell /usr/sbin/nologin ats

COPY --from=builder /opt/venv /opt/venv

# Código-fonte e configurações embarcadas; os volumes do host sobrescrevem
# /app/data e /app/config em tempo de execução.
COPY --chown=10001:10001 src /app/src
COPY --chown=10001:10001 config /app/config
COPY --chown=10001:10001 pyproject.toml /app/pyproject.toml

RUN mkdir -p /app/data/output && chown -R 10001:10001 /app

USER 10001:10001
WORKDIR /app

ENTRYPOINT ["ats-check"]