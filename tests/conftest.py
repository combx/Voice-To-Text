"""Shared pytest fixtures to isolate tests from host environment variables."""

import pytest

_BOT_ENV_VARS = (
    "BOT_TOKEN",
    "ADMIN_ID",
    "ASSEMBLYAI_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODELS",
    "MAX_AUDIO_DURATION",
    "MAX_FILE_SIZE",
    "LOG_LEVEL",
    "ASSEMBLYAI_INITIAL_BALANCE",
    "ASSEMBLYAI_RATE_PER_HOUR",
    "YOUTUBE_COOKIES_FILE",
)


@pytest.fixture(autouse=True)
def isolate_bot_env(monkeypatch):
    """Clear bot-related host env vars before each test so local .env/shell values never leak."""
    for var in _BOT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
