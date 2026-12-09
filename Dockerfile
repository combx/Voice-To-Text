FROM python:3.11-slim

ARG APP_UID=1000
ARG APP_GID=1000

# Install FFmpeg and create non-root user
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/* && \
    groupadd -g ${APP_GID} appuser && \
    useradd -u ${APP_UID} -g ${APP_GID} -m -s /usr/sbin/nologin appuser

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only runtime application code (owned by root, read-only for appuser)
ENV PYTHONDONTWRITEBYTECODE=1
COPY bot/ ./bot/

# Create writable data directory for SQLite
RUN mkdir -p /app/data && chown ${APP_UID}:${APP_GID} /app/data

USER appuser

CMD ["python", "-m", "bot.main"]
