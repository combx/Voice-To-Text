"""Unit tests for environment configuration loading."""

import pytest

from bot.config import DEFAULT_MODELS, _parse_models, load_config


def test_parse_models_splits_and_strips_whitespace():
    assert _parse_models(" model/a:free , model/b:free ,, ") == [
        "model/a:free",
        "model/b:free",
    ]


def test_parse_models_returns_defaults_for_blank_input():
    result = _parse_models("   ,  ")
    assert result == DEFAULT_MODELS
    assert result is not DEFAULT_MODELS


def test_load_config_requires_bot_token(monkeypatch):
    monkeypatch.delenv("BOT_TOKEN", raising=False)
    monkeypatch.setenv("ADMIN_ID", "12345")

    with pytest.raises(ValueError, match="BOT_TOKEN"):
        load_config()


def test_load_config_requires_admin_id(monkeypatch):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.delenv("ADMIN_ID", raising=False)

    with pytest.raises(ValueError, match="ADMIN_ID"):
        load_config()


def test_load_config_uses_defaults_when_optional_vars_unset(monkeypatch):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("ADMIN_ID", "42")
    for var in (
        "ASSEMBLYAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODELS",
        "MAX_AUDIO_DURATION",
        "MAX_FILE_SIZE",
        "LOG_LEVEL",
        "ASSEMBLYAI_INITIAL_BALANCE",
        "ASSEMBLYAI_RATE_PER_HOUR",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = load_config()

    assert cfg.bot.token == "test-token"
    assert cfg.bot.admin_id == 42
    assert cfg.assemblyai.api_key == ""
    assert cfg.openrouter.api_key == ""
    assert cfg.openrouter.models == DEFAULT_MODELS
    assert cfg.app.max_audio_duration == 7200
    assert cfg.app.max_file_size == 20971520
    assert cfg.app.log_level == "INFO"
    assert cfg.app.assemblyai_initial_balance == 50.0
    assert cfg.app.assemblyai_rate_per_hour == 0.17


def test_load_config_parses_overrides(monkeypatch):
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("ADMIN_ID", "42")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aai-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("OPENROUTER_MODELS", "custom/m1:free, custom/m2:free")
    monkeypatch.setenv("MAX_AUDIO_DURATION", "3600")
    monkeypatch.setenv("MAX_FILE_SIZE", "10485760")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("ASSEMBLYAI_INITIAL_BALANCE", "25.5")
    monkeypatch.setenv("ASSEMBLYAI_RATE_PER_HOUR", "0.20")

    cfg = load_config()

    assert cfg.assemblyai.api_key == "aai-key"
    assert cfg.openrouter.api_key == "or-key"
    assert cfg.openrouter.models == ["custom/m1:free", "custom/m2:free"]
    assert cfg.app.max_audio_duration == 3600
    assert cfg.app.max_file_size == 10485760
    assert cfg.app.log_level == "DEBUG"
    assert cfg.app.assemblyai_initial_balance == 25.5
    assert cfg.app.assemblyai_rate_per_hour == 0.20
