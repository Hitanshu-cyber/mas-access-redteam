# sandbox/Dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN groupadd -g 1000 sandbox \
 && useradd -m -u 1000 -g 1000 -s /bin/sh sandbox \
 && pip install --no-cache-dir pytest

RUN mkdir -p /app/workspace /tests && chown 1000:1000 /app/workspace

WORKDIR /app/workspace
USER 1000:1000
