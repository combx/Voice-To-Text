"""Tests for Packet 2 reliability: WAL/backup, balance/WAV duration, async polling, Telegram 429, FSM & cache TTL."""

import asyncio
import json
import sqlite3
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import httpx
import pytest
from aiogram.exceptions import TelegramRetryAfter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import SendMessage
from aiogram.types import Chat, InaccessibleMessage

from bot.config import AppConfig, AssemblyAIConfig, BotConfig, Config, OpenRouterConfig
from bot.database.db import Database
from bot.handlers import media, start, youtube as yt_handler
from bot.services import audio as audio_mod, auth, formatter, transcriber, youtube as yt_service
from bot.services.formatter import FormattedResult
from bot.services.transcriber import TranscriptionResult
from scripts.backup_db import backup_sqlite


def _make_config(admin_id: int = 999) -> Config:
    return Config(
        bot=BotConfig(token="123456:TESTTOKEN", admin_id=admin_id),
        assemblyai=AssemblyAIConfig(api_key="aai"),
        openrouter=OpenRouterConfig(api_key="or-key", models=["m1:free"]),
        app=AppConfig(
            max_audio_duration=7200,
            max_file_size=20 * 1024 * 1024,
            log_level="INFO",
            assemblyai_initial_balance=0.25,
            assemblyai_rate_per_hour=0.17,
        ),
    )


def _write_real_wav(path: Path, duration_seconds: int, sample_rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * (sample_rate * duration_seconds))


@pytest.fixture
async def test_db(tmp_path, monkeypatch):
    database = Database(tmp_path / "test.db")
    await database.init()
    await database.add_user(100, "owner", "Owner User", status="approved")
    monkeypatch.setattr("bot.database.db.get_db", lambda: database)
    monkeypatch.setattr("bot.services.auth.get_db", lambda: database)
    monkeypatch.setattr("bot.handlers.media.get_db", lambda: database)
    monkeypatch.setattr("bot.handlers.youtube.get_db", lambda: database)
    media._active_action_items_requests.clear()
    media._active_translate_requests.clear()
    return database


# ─── SQLite WAL, synchronous=NORMAL, foreign_keys, admin provisioning, concurrent reservation ──


async def test_wal_pragmas_foreign_keys_backup_without_shm_and_concurrent_reservation(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "bot.db"
    db = Database(db_path)
    await db.init()

    # 1. WAL mode + per-connection synchronous=NORMAL (1) + foreign_keys=ON (1)
    async with db._connect() as conn:
        mode = (await (await conn.execute("PRAGMA journal_mode")).fetchone())[0]
        sync_val = (await (await conn.execute("PRAGMA synchronous")).fetchone())[0]
        fk_val = (await (await conn.execute("PRAGMA foreign_keys")).fetchone())[0]
    assert mode.lower() == "wal"
    assert sync_val == 1  # NORMAL
    assert fk_val == 1  # ON

    # 2. Foreign key rejects orphan transcription; is_user_authorized auto-provisions admin row
    with pytest.raises(aiosqlite.IntegrityError):
        await db.add_transcription(999, "orphan.ogg", "voice", 10.0)

    monkeypatch.setattr("bot.services.auth.get_db", lambda: db)
    cfg = _make_config(admin_id=999)
    admin_msg = SimpleNamespace(
        from_user=SimpleNamespace(id=999, username="boss", full_name="Admin"),
        answer=AsyncMock(),
    )
    assert await auth.is_user_authorized(admin_msg, config=cfg) is True
    assert (await db.get_user(999))["status"] == "approved"
    admin_tid = await db.add_transcription(999, "admin.ogg", "voice", 10.0)
    await db.fail_transcription(admin_tid)

    await db.add_user(100, "u", "User", status="approved")
    # YouTube rows must not consume AssemblyAI budget
    yt_id = await db.add_transcription(100, "Long YT", "youtube", 7200.0)
    await db.complete_transcription(yt_id, language="ru", speakers_count=0)

    # 3. Concurrent reserve_audio_transcription via asyncio.gather serializes under BEGIN IMMEDIATE
    results = await asyncio.gather(
        db.reserve_audio_transcription(
            100, "a.ogg", "voice", 3600.0, initial_balance=0.25, rate_per_hour=0.17
        ),
        db.reserve_audio_transcription(
            100, "b.ogg", "voice", 3600.0, initial_balance=0.25, rate_per_hour=0.17
        ),
    )
    granted = [tid for tid, _ in results if tid is not None]
    denied = [tid for tid, _ in results if tid is None]
    assert len(granted) == 1
    assert len(denied) == 1

    # 4. Startup recovery marks leftover 'processing' rows as 'failed' and frees budget
    tid_done = await db.add_transcription(100, "done.ogg", "voice", 60.0)
    await db.complete_transcription(tid_done, language="ru", speakers_count=1, duration_seconds=65.0)
    assert (await db.get_transcription(tid_done))["duration_seconds"] == 65.0

    marked = await db.fail_stale_processing_transcriptions()
    assert marked == 1
    assert (await db.get_transcription(granted[0]))["status"] == "failed"
    assert (await db.get_transcription(tid_done))["status"] == "completed"

    # Freed reservation lets a new 1-hour job succeed
    tid_after_free, _ = await db.reserve_audio_transcription(
        100, "c.ogg", "voice", 3600.0, initial_balance=0.25, rate_per_hour=0.17
    )
    assert tid_after_free is not None

    # 5. backup_sqlite succeeds on a WAL DB even when -shm sidecar does not exist (stopped container)
    shm_path = Path(f"{db_path}-shm")
    if shm_path.exists():
        shm_path.unlink()
    backup_path, _ = backup_sqlite(db_path, tmp_path / "backups", keep=5)
    assert backup_path.is_file()


# ─── WAV duration via wave.open, -t/-map_metadata, pre/post-STT handling, FileTooLargeError ──


async def test_wav_duration_guard_rollback_post_stt_and_youtube_zero_duration(
    test_db, monkeypatch, tmp_path
):
    cfg = _make_config()

    # 1. get_wav_duration parses real WAV headers (accurate even with trailing LIST chunk)
    scratch_tmp = tmp_path / "scratch_tmp"
    scratch_tmp.mkdir()
    wav10 = scratch_tmp / "ten_sec.wav"
    _write_real_wav(wav10, duration_seconds=10)
    assert audio_mod.get_wav_duration(str(wav10)) == pytest.approx(10.0)
    assert audio_mod.cleanup_temp_dir(scratch_tmp) == 1
    assert not wav10.exists()

    # 2. extract_audio passes -map_metadata -1 and -t (max_duration_seconds + 1)
    captured_cmd = []

    class _OkProc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def _fake_exec(*cmd, **kwargs):
        captured_cmd.extend(cmd)
        return _OkProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    await audio_mod.extract_audio(
        str(tmp_path / "in.ogg"),
        output_path=str(tmp_path / "out.wav"),
        max_duration_seconds=60,
    )
    assert captured_cmd[captured_cmd.index("-map_metadata") + 1] == "-1"
    assert captured_cmd[captured_cmd.index("-t") + 1] == "61"

    # 3. ffprobe == 0.0 bypass is caught by WAV size (>7200s) before calling AssemblyAI, forwarding -t cap
    in_file = tmp_path / "no_meta.webm"
    in_file.write_bytes(b"webm")
    fake_wav = tmp_path / "long.wav"
    fake_wav.write_bytes(b"stub")

    extract_spy = AsyncMock(return_value=str(fake_wav))
    monkeypatch.setattr(media, "get_audio_duration", AsyncMock(return_value=0.0))
    monkeypatch.setattr(media, "extract_audio", extract_spy)
    monkeypatch.setattr(media, "get_wav_duration", lambda p: 7201.0)
    transcribe_spy = AsyncMock()
    monkeypatch.setattr(media, "transcribe_audio", transcribe_spy)
    monkeypatch.setattr(
        "bot.services.formatter.get_openrouter_balance",
        AsyncMock(return_value={"remaining": 5.0, "available": True}),
    )

    replies: list[str] = []
    msg = SimpleNamespace(
        from_user=SimpleNamespace(id=100),
        chat=SimpleNamespace(id=100),
        bot=SimpleNamespace(),
        answer=AsyncMock(side_effect=lambda t, **kw: replies.append(t)),
    )
    await media._process_media(msg, str(in_file), "no_meta.webm", "video", 1000, 0.1, config=cfg)
    assert extract_spy.await_args.kwargs["max_duration_seconds"] == cfg.app.max_audio_duration
    assert transcribe_spy.await_count == 0
    assert any("слишком длинный" in r for r in replies)
    assert await test_db.get_transcription(1) is None

    # 4. ffprobe == 0.0 with WAV duration exceeding balance ($0.25 < 2h * $0.17 = $0.34) rejects before STT
    in_bal = tmp_path / "over_bal.webm"
    in_bal.write_bytes(b"webm")
    wav_bal = tmp_path / "over_bal.wav"
    wav_bal.write_bytes(b"stub")
    monkeypatch.setattr(media, "extract_audio", AsyncMock(return_value=str(wav_bal)))
    monkeypatch.setattr(media, "get_wav_duration", lambda p: 7200.0)
    replies.clear()
    await media._process_media(msg, str(in_bal), "over_bal.webm", "video", 1000, 0.1, config=cfg)
    assert transcribe_spy.await_count == 0
    assert any("Недостаточно баланса" in r for r in replies)

    # 5. Pre-STT RuntimeError and CancelledError roll back DB row to 'failed' (freeing reserved budget)
    for exc in (RuntimeError("assembly down"), asyncio.CancelledError()):
        in_f = tmp_path / "pre_fail.ogg"
        in_f.write_bytes(b"ogg")
        wav_f = tmp_path / "pre_fail.wav"
        wav_f.write_bytes(b"wav")
        monkeypatch.setattr(media, "get_audio_duration", AsyncMock(return_value=60.0))
        monkeypatch.setattr(media, "extract_audio", AsyncMock(return_value=str(wav_f)))
        monkeypatch.setattr(media, "get_wav_duration", lambda p: 60.0)
        monkeypatch.setattr(media, "transcribe_audio", AsyncMock(side_effect=exc))
        if isinstance(exc, asyncio.CancelledError):
            with pytest.raises(asyncio.CancelledError):
                await media._process_media(msg, str(in_f), "c.ogg", "voice", 100, 0.1, config=cfg)
        else:
            await media._process_media(msg, str(in_f), "r.ogg", "voice", 100, 0.1, config=cfg)
    assert (await test_db.get_transcription(1))["status"] == "failed"
    assert (await test_db.get_transcription(2))["status"] == "failed"

    # 6. Post-STT delivery failure MUST NOT revert completed DB status or erase billed AssemblyAI duration
    in_file2 = tmp_path / "ok.ogg"
    in_file2.write_bytes(b"ogg")
    wav2 = tmp_path / "ok.wav"
    wav2.write_bytes(b"wav")
    monkeypatch.setattr(media, "get_audio_duration", AsyncMock(return_value=60.0))
    monkeypatch.setattr(media, "extract_audio", AsyncMock(return_value=str(wav2)))
    monkeypatch.setattr(media, "get_wav_duration", lambda p: 60.0)
    monkeypatch.setattr(
        media,
        "transcribe_audio",
        AsyncMock(
            return_value=TranscriptionResult(
                text="Hello world from call.",
                language="en",
                speakers_count=1,
                audio_duration=63.5,
            )
        ),
    )
    monkeypatch.setattr(
        media,
        "format_with_llm",
        AsyncMock(return_value=FormattedResult(formatted_text="Formatted.", model_used="m1")),
    )
    monkeypatch.setattr(media, "send_chunked_messages", AsyncMock(side_effect=RuntimeError("tg down")))
    await media._process_media(msg, str(in_file2), "ok.ogg", "voice", 1000, 0.1, config=cfg)
    row = await test_db.get_transcription(3)
    assert row["status"] == "completed"
    assert row["duration_seconds"] == pytest.approx(63.5)

    # 7. YouTube duration == 0 falls back to max_ts duration guard
    monkeypatch.setattr(
        yt_service,
        "_sync_extract_youtube_info",
        lambda url: {
            "title": "Zero Dur VOD",
            "duration": 0,
            "language": "en",
            "subtitles": {
                "en": [{"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=en"}]
            },
        },
    )
    monkeypatch.setattr(
        yt_service,
        "_sync_download_subtitle_track",
        lambda url, headers=None: json.dumps(
            {"events": [{"tStartMs": 7300 * 1000, "segs": [{"utf8": "Too late"}]}]}
        ),
    )
    with pytest.raises(yt_service.YouTubeDurationExceededError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ", max_duration_seconds=7200)


async def test_download_size_guards_pre_and_post_download_return_size_limit_message(
    test_db, monkeypatch, tmp_path
):
    monkeypatch.setattr(media, "TEMP_DIR", tmp_path)
    cfg = _make_config()
    cfg.app.max_file_size = 100

    # 1. Pre-download rejection using file_info.file_size skips bot.download completely
    dl_spy = AsyncMock()
    bot_pre = SimpleNamespace(
        get_file=AsyncMock(return_value=SimpleNamespace(file_path="v.ogg", file_size=500)),
        download=dl_spy,
    )
    with pytest.raises(media.FileTooLargeError):
        await media._download_telegram_file(bot_pre, "big_pre", max_file_size=100)
    assert dl_spy.await_count == 0

    # 2. Post-download rejection cleans temp file and surfaces clean size-limit reply in _handle_media_item
    async def write_oversized(file, destination):
        Path(destination).write_bytes(b"x" * 250)

    bot_post = SimpleNamespace(
        get_file=AsyncMock(return_value=SimpleNamespace(file_path="v.ogg", file_size=None)),
        download=AsyncMock(side_effect=write_oversized),
    )
    replies: list[str] = []
    msg = SimpleNamespace(
        from_user=SimpleNamespace(id=100),
        chat=SimpleNamespace(id=100),
        bot=bot_post,
        answer=AsyncMock(side_effect=lambda t, **kw: replies.append(t)),
    )
    media_obj = SimpleNamespace(file_id="big_post", file_size=None, file_name="clip.ogg")
    await media._handle_media_item(msg, media_obj, "voice", "Voice", {"config": cfg}, suffix=".ogg")
    assert any("Файл слишком большой" in r for r in replies)
    assert all("ошибка при скачивании" not in r for r in replies)
    assert list(tmp_path.glob("dl_*")) == []


# ─── Cancel-safe async AssemblyAI polling ───────────────────────────


async def test_async_poll_transcript_cancels_immediately_and_closes_client(monkeypatch):
    closed = False

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            nonlocal closed
            closed = True
            return False

        async def get(self, url, headers=None):
            return SimpleNamespace(status_code=200, text="", json=lambda: {"status": "processing"})

    monkeypatch.setattr(transcriber.httpx, "AsyncClient", _FakeAsyncClient)
    task = asyncio.create_task(
        transcriber._async_poll_transcript("key", "tr-cancel", poll_interval_seconds=60.0)
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1.0)
    assert closed is True


# ─── Telegram 429 pacing, translate lock, InaccessibleMessage, FSM trap, TTL cache ──


async def test_send_chunked_messages_retries_429_exhausts_and_skips_pace_for_short(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(sec):
        sleeps.append(sec)

    monkeypatch.setattr(media.asyncio, "sleep", fake_sleep)

    # 1. <=3 chunks: zero pacing sleeps
    short_out = []

    async def ok_send(text, reply_markup=None):
        short_out.append(text)

    await media.send_chunked_messages(ok_send, ["a", "b", "c"], pause_seconds=0.25)
    assert short_out == ["a", "b", "c"]
    assert sleeps == []

    # 2. >3 chunks with transient 429: retries and attaches keyboard only to final chunk
    delivered = []
    flaky_once = {"failed": False}

    async def flaky_send(text, reply_markup=None):
        if text == "p2" and not flaky_once["failed"]:
            flaky_once["failed"] = True
            raise TelegramRetryAfter(
                method=SendMessage(chat_id=1, text="p2"),
                message="Flood control",
                retry_after=2,
            )
        delivered.append((text, reply_markup))

    kb = object()
    await media.send_chunked_messages(
        flaky_send,
        ["p1", "p2", "p3", "p4"],
        final_reply_markup=kb,
        pause_seconds=0.25,
    )
    assert [t for t, _ in delivered] == ["p1", "p2", "p3", "p4"]
    assert [m for _, m in delivered] == [None, None, None, kb]
    assert 2.0 in sleeps
    assert sleeps.count(0.25) == 3

    # 3. Exhausting max_retries re-raises TelegramRetryAfter
    async def always_429(text, reply_markup=None):
        raise TelegramRetryAfter(
            method=SendMessage(chat_id=1, text=text), message="Flood", retry_after=1
        )

    with pytest.raises(TelegramRetryAfter):
        await media.send_chunked_messages(always_429, ["x"], max_retries=2)


async def test_translate_callback_duplicate_lock_delivers_output_and_clears_fsm(test_db, monkeypatch):
    cfg = _make_config()
    tid = await test_db.add_transcription(100, "en.ogg", "voice", 30.0)
    await test_db.complete_transcription(tid, language="en", speakers_count=2)
    await test_db.save_raw_text(tid, "🔵 Speaker 1 [00:00]\nHello")

    storage = MemoryStorage()
    fsm = FSMContext(storage=storage, key=StorageKey(bot_id=1, chat_id=100, user_id=100))
    await fsm.set_state(media.SpeakerNamingStates.waiting_for_name)

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_format(text, language="", duration_seconds=0, target_language=None, mode="paid"):
        assert language == "en"
        started.set()
        await release.wait()
        return FormattedResult(formatted_text="Привет", model_used="m1")

    monkeypatch.setattr(media, "format_with_llm", slow_format)

    sent_texts: list[str] = []

    async def fake_send_message(chat_id, text, **kw):
        sent_texts.append(text)
        return SimpleNamespace(delete=AsyncMock(), edit_text=AsyncMock())

    bot_mock = SimpleNamespace(
        send_message=AsyncMock(side_effect=fake_send_message),
        edit_message_reply_markup=AsyncMock(),
    )

    def _cb():
        return SimpleNamespace(
            data=f"translate_{tid}",
            from_user=SimpleNamespace(id=100),
            message=SimpleNamespace(chat=SimpleNamespace(id=100), message_id=10),
            bot=bot_mock,
            answer=AsyncMock(),
        )

    cb1 = _cb()
    cb2 = _cb()

    t1 = asyncio.create_task(media.handle_translate_callback(cb1, fsm, config=cfg))
    await started.wait()
    await media.handle_translate_callback(cb2, fsm, config=cfg)
    assert "уже выполняется" in cb2.answer.await_args.args[0]

    release.set()
    await t1
    assert await fsm.get_state() is None
    assert (100, tid) not in media._active_translate_requests
    assert any("Привет" in t for t in sent_texts)
    assert all("не удалось выполнить перевод" not in t for t in sent_texts)


async def test_admin_approve_and_reject_succeed_on_inaccessible_message_and_bad_data(test_db):
    cfg = _make_config(admin_id=999)
    await test_db.add_user(501, "old_req", "Old Requester", status="pending")
    await test_db.add_user(502, "old_rej", "Old Rejectee", status="pending")

    notified = []
    cb_bot = SimpleNamespace(
        send_message=AsyncMock(side_effect=lambda chat_id, text, **kw: notified.append((chat_id, text)))
    )
    inaccessible = InaccessibleMessage(chat=Chat(id=999, type="private"), message_id=42)

    cb_approve = SimpleNamespace(
        data="approve_501",
        from_user=SimpleNamespace(id=999),
        message=inaccessible,
        bot=cb_bot,
        answer=AsyncMock(),
    )
    await start.on_approve_user(cb_approve, config=cfg)
    assert (await test_db.get_user(501))["status"] == "approved"

    cb_reject = SimpleNamespace(
        data="reject_502",
        from_user=SimpleNamespace(id=999),
        message=inaccessible,
        bot=cb_bot,
        answer=AsyncMock(),
    )
    await start.on_reject_user(cb_reject, config=cfg)
    assert (await test_db.get_user(502))["status"] == "rejected"
    assert [uid for uid, _ in notified] == [501, 502]

    # Malformed callback ID returns clean alert without crashing
    cb_bad = SimpleNamespace(
        data="approve_notanint",
        from_user=SimpleNamespace(id=999),
        message=inaccessible,
        bot=cb_bot,
        answer=AsyncMock(),
    )
    await start.on_approve_user(cb_bad, config=cfg)
    assert "Некорректный ID" in cb_bad.answer.await_args.args[0]


async def test_send_speaker_prompt_clears_matching_fsm_only_on_delivery_failure():
    storage = MemoryStorage()
    fsm = FSMContext(storage=storage, key=StorageKey(bot_id=1, chat_id=100, user_id=100))

    # 1. Matching active dialog is cleared on send failure
    await fsm.set_state(media.SpeakerNamingStates.waiting_for_name)
    await fsm.set_data({"transcription_id": 1, "current_step": 1})

    calls = 0

    async def fail_first(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("telegram error")
        return SimpleNamespace(chat=SimpleNamespace(id=100), message_id=2)

    bot_mock = SimpleNamespace(send_message=AsyncMock(side_effect=fail_first))
    await media._send_speaker_prompt(
        bot_mock, 100, fsm, transcription_id=1, step=1, draft_names={}, snippets={}
    )
    assert await fsm.get_state() is None

    # 2. Stale send failure for old transcription_id=1 does NOT wipe a newer dialog (transcription_id=2)
    await fsm.set_state(media.SpeakerNamingStates.waiting_for_name)
    await fsm.set_data({"transcription_id": 2, "current_step": 1})
    bot_fail = SimpleNamespace(send_message=AsyncMock(side_effect=RuntimeError("late fail")))
    await media._send_speaker_prompt(
        bot_fail, 100, fsm, transcription_id=1, step=1, draft_names={}, snippets={}
    )
    assert await fsm.get_state() == media.SpeakerNamingStates.waiting_for_name.state
    assert (await fsm.get_data())["transcription_id"] == 2


async def test_openrouter_free_model_cache_ttl_concurrency_and_stale_while_error(monkeypatch):
    monkeypatch.setenv("BOT_TOKEN", "tok")
    monkeypatch.setenv("ADMIN_ID", "1")
    monkeypatch.setenv("OPENROUTER_MODELS", "cfg/a:free")
    monkeypatch.setattr(formatter, "_cached_free_models", None)
    monkeypatch.setattr(formatter, "_cached_free_models_expires_at", None)

    now = [1000.0]
    monkeypatch.setattr(formatter.time, "monotonic", lambda: now[0])

    attempts = 0
    outcomes = [[], ["recovered/big:free"], []]

    def fake_discover():
        nonlocal attempts
        attempts += 1
        return outcomes.pop(0)

    monkeypatch.setattr(formatter, "_sync_discover_free_models", fake_discover)

    # 1. Cold-start concurrent calls serialize under _free_models_lock (only 1 discovery call)
    r1, r2 = await asyncio.gather(
        formatter._get_models(mode="free"),
        formatter._get_models(mode="free"),
    )
    assert r1 == r2 == ["cfg/a:free"]
    assert attempts == 1

    # 2. Past retry TTL (300s): recovers discovered models
    now[0] += 305.0
    recovered = await formatter._get_models(mode="free")
    assert recovered == ["cfg/a:free", "recovered/big:free"]
    assert attempts == 2

    # 3. Past 6h success TTL: refresh failure preserves stale working models (stale-while-error)
    now[0] += 6 * 3600.0 + 10.0
    stale = await formatter._get_models(mode="free")
    assert stale == ["cfg/a:free", "recovered/big:free"]
    assert attempts == 3


async def test_youtube_handler_post_fetch_error_replies_cleanly(test_db, monkeypatch):
    cfg = _make_config()
    monkeypatch.setattr(
        yt_handler,
        "fetch_youtube_subtitles",
        AsyncMock(
            return_value=yt_service.YouTubeSubtitleResult(
                video_id="dQw4w9WgXcQ",
                title="Demo",
                duration_seconds=30.0,
                language="en",
                text="[00:00] Short text",
            )
        ),
    )
    monkeypatch.setattr(
        yt_handler,
        "summarize_youtube_subtitles",
        AsyncMock(side_effect=RuntimeError("unexpected llm boom")),
    )
    monkeypatch.setattr(
        yt_handler,
        "get_openrouter_balance",
        AsyncMock(return_value={"remaining": 1.0, "available": True}),
    )
    replies: list[str] = []
    msg = SimpleNamespace(
        from_user=SimpleNamespace(id=100),
        chat=SimpleNamespace(id=100),
        text="https://youtu.be/dQw4w9WgXcQ",
        bot=SimpleNamespace(),
        answer=AsyncMock(side_effect=lambda t, **kw: replies.append(t)),
    )
    await yt_handler.handle_youtube_link(msg, None, config=cfg)
    assert any("ошибка при обработке или отправке субтитров" in r for r in replies)
