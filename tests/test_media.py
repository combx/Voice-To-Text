"""Unit tests for media document routing and periodic cleanup loop."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import bot.handlers.media as media
import bot.main as bot_main
from bot.config import AppConfig, AssemblyAIConfig, BotConfig, Config, OpenRouterConfig


def _make_config() -> Config:
    return Config(
        bot=BotConfig(token="tok", admin_id=1),
        assemblyai=AssemblyAIConfig(api_key="aai"),
        openrouter=OpenRouterConfig(api_key="or"),
        app=AppConfig(
            max_audio_duration=7200,
            max_file_size=20_971_520,
            log_level="INFO",
            assemblyai_initial_balance=50.0,
            assemblyai_rate_per_hour=0.17,
        ),
    )


@pytest.mark.parametrize(
    ("filename", "expected_type"),
    [
        ("call_recording.mp4", "video"),
        ("podcast.MP3", "audio"),
    ],
)
async def test_handle_document_resolves_media_type_and_forwards_to_pipeline(
    monkeypatch, filename, expected_type
):
    answers = []
    message = SimpleNamespace(
        from_user=SimpleNamespace(id=1),
        bot=object(),
        document=SimpleNamespace(file_id="doc-1", file_name=filename, file_size=1024),
        answer=AsyncMock(side_effect=lambda text, **kw: answers.append(text)),
    )

    monkeypatch.setattr(media, "is_user_authorized", AsyncMock(return_value=True))
    monkeypatch.setattr(
        media,
        "_download_telegram_file",
        AsyncMock(return_value=("/tmp/doc-1", 0.2)),
    )
    process_mock = AsyncMock()
    monkeypatch.setattr(media, "_process_media", process_mock)

    await media.handle_document(message, config=_make_config())

    process_mock.assert_awaited_once()
    call_args = process_mock.await_args.args
    assert call_args[1] == "/tmp/doc-1"
    assert call_args[2] == filename
    assert call_args[3] == expected_type


async def test_handle_document_rejects_unsupported_extension_without_download(monkeypatch):
    answers = []
    message = SimpleNamespace(
        from_user=SimpleNamespace(id=1),
        bot=object(),
        document=SimpleNamespace(file_id="doc-2", file_name="notes.pdf", file_size=1024),
        answer=AsyncMock(side_effect=lambda text, **kw: answers.append(text)),
    )

    monkeypatch.setattr(media, "is_user_authorized", AsyncMock(return_value=True))
    download_mock = AsyncMock()
    monkeypatch.setattr(media, "_download_telegram_file", download_mock)

    await media.handle_document(message, config=_make_config())

    download_mock.assert_not_awaited()
    assert any("не поддерживается" in text for text in answers)


async def test_periodic_raw_text_cleanup_survives_error_and_cancels_cleanly():
    received_retention = []
    two_runs_done = asyncio.Event()

    class FakeDB:
        async def cleanup_old_raw_texts(self, retention_days: int) -> int:
            received_retention.append(retention_days)
            if len(received_retention) == 1:
                raise RuntimeError("transient db lock")
            two_runs_done.set()
            return 2

    task = asyncio.create_task(
        bot_main._periodic_raw_text_cleanup(FakeDB(), retention_days=180, interval_seconds=0)
    )
    try:
        await asyncio.wait_for(two_runs_done.wait(), timeout=1.0)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert len(received_retention) >= 2
    assert all(days == 180 for days in received_retention)
