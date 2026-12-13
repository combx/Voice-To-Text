"""Tests for Packet 1 security, HTML safety, private-chat middleware, token redaction, and stability."""

import datetime
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import Chat, Message as TgMessage, Update, User

from bot.config import AppConfig, AssemblyAIConfig, BotConfig, Config, OpenRouterConfig
from bot.database.db import Database
from bot.handlers import admin, media, start, youtube as yt_handler
from bot.main import (
    TelegramTokenRedactingFormatter,
    configure_dispatcher_middlewares,
    redact_bot_tokens,
)
from bot.services.transcriber import TranscriptionResult


def _make_config(admin_id: int = 999) -> Config:
    return Config(
        bot=BotConfig(token="123456:TESTTOKEN", admin_id=admin_id),
        assemblyai=AssemblyAIConfig(api_key="aai"),
        openrouter=OpenRouterConfig(api_key="or-key", models=["m1:free"]),
        app=AppConfig(
            max_audio_duration=7200,
            max_file_size=20 * 1024 * 1024,
            log_level="INFO",
            assemblyai_initial_balance=50.0,
            assemblyai_rate_per_hour=0.17,
        ),
    )


@pytest.fixture
async def test_db(tmp_path, monkeypatch):
    database = Database(tmp_path / "test.db")
    await database.init()
    monkeypatch.setattr("bot.database.db.get_db", lambda: database)
    monkeypatch.setattr("bot.services.auth.get_db", lambda: database)
    monkeypatch.setattr("bot.handlers.media.get_db", lambda: database)
    monkeypatch.setattr("bot.handlers.youtube.get_db", lambda: database)
    return database


def test_bot_token_redaction_covers_messages_and_tracebacks():
    bare_token = "8069332214:AAH_secret-Token_99"
    raw = f"Failed GET https://api.telegram.org/file/bot{bare_token}/voice/a.ogg (token={bare_token})"
    redacted = redact_bot_tokens(raw, secret_tokens=(bare_token,))
    assert "AAH_secret-Token_99" not in redacted
    assert "8069332214" not in redacted
    assert "bot<REDACTED>/voice/a.ogg" in redacted
    assert "(token=<REDACTED>)" in redacted

    formatter = TelegramTokenRedactingFormatter(
        "%(levelname)s | %(message)s", secret_tokens=(bare_token,)
    )
    try:
        raise RuntimeError(raw)
    except RuntimeError:
        import sys

        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Download error: %s",
            args=(raw,),
            exc_info=sys.exc_info(),
        )
    formatted = formatter.format(record)
    assert "AAH_secret-Token_99" not in formatted
    assert "8069332214" not in formatted
    assert "bot<REDACTED>" in formatted
    assert "(token=<REDACTED>)" in formatted


async def test_admin_and_start_escape_html_and_split_users_and_support_caption(test_db):
    cfg = _make_config(admin_id=999)
    await test_db.add_user(
        101,
        "evil_user",
        '<a href="https://evil.test">Admin</a> & <bad>',
        status="pending",
    )

    sent_admin: list[str] = []

    async def answer(text, **kwargs):
        sent_admin.append(text)

    bot_mock = SimpleNamespace(send_message=AsyncMock())

    # 1. /approve and /revoke usage hints escape <user_id>
    msg_bad_approve = SimpleNamespace(
        from_user=SimpleNamespace(id=999),
        text="/approve",
        caption=None,
        bot=bot_mock,
        answer=AsyncMock(side_effect=answer),
    )
    await admin.cmd_approve(msg_bad_approve)
    assert "&lt;user_id&gt;" in sent_admin[-1]
    assert "<user_id>" not in sent_admin[-1]

    msg_bad_revoke = SimpleNamespace(
        from_user=SimpleNamespace(id=999),
        text="/revoke",
        caption=None,
        bot=bot_mock,
        answer=AsyncMock(side_effect=answer),
    )
    await admin.cmd_revoke(msg_bad_revoke)
    assert "&lt;user_id&gt;" in sent_admin[-1]
    assert "<user_id>" not in sent_admin[-1]

    # 2. /approve and /revoke work from caption when message.text is None and escape full_name
    msg_caption_approve = SimpleNamespace(
        from_user=SimpleNamespace(id=999),
        text=None,
        caption="/approve 101",
        bot=bot_mock,
        answer=AsyncMock(side_effect=answer),
    )
    await admin.cmd_approve(msg_caption_approve)
    assert "&lt;a href=" in sent_admin[-1]
    assert "&amp; &lt;bad&gt;" in sent_admin[-1]
    assert "<bad>" not in sent_admin[-1]

    msg_caption_revoke = SimpleNamespace(
        from_user=SimpleNamespace(id=999),
        text=None,
        caption="/revoke 101",
        bot=bot_mock,
        answer=AsyncMock(side_effect=answer),
    )
    await admin.cmd_revoke(msg_caption_revoke)
    assert "&lt;a href=" in sent_admin[-1]
    assert "&amp; &lt;bad&gt;" in sent_admin[-1]
    assert "<bad>" not in sent_admin[-1]
    assert (await test_db.get_user(101))["status"] == "rejected"

    # 3. /users escapes untrusted names and splits long output >4096 chars
    for uid in range(200, 290):
        await test_db.add_user(uid, f"user_{uid}", f"User {uid} <tag> " + ("X" * 35), status="approved")

    sent_admin.clear()
    msg_users = SimpleNamespace(
        from_user=SimpleNamespace(id=999),
        text="/users",
        caption=None,
        bot=bot_mock,
        answer=AsyncMock(side_effect=answer),
    )
    await admin.cmd_users(msg_users)
    assert len(sent_admin) >= 2
    assert all(len(chunk) <= 4096 for chunk in sent_admin)
    combined = "\n".join(sent_admin)
    assert "&lt;bad&gt;" in combined
    assert "<bad>" not in combined
    assert '<a href="https://evil.test">' not in combined

    # 4. on_request_access escapes full_name & username; on_approve_user escapes callback.message.text
    admin_msgs: list[str] = []
    cb_bot = SimpleNamespace(
        send_message=AsyncMock(side_effect=lambda chat_id, text, **kw: admin_msgs.append(text))
    )
    cb_req = SimpleNamespace(
        data="request_access",
        from_user=SimpleNamespace(id=555, username="x<y>", full_name="<b>Fake</b> & <tag>"),
        bot=cb_bot,
        message=SimpleNamespace(edit_text=AsyncMock()),
        answer=AsyncMock(),
    )
    await start.on_request_access(cb_req, config=cfg)
    assert "&lt;b&gt;Fake&lt;/b&gt; &amp; &lt;tag&gt;" in admin_msgs[-1]
    assert "<b>Fake</b>" not in admin_msgs[-1]
    assert "@x&lt;y&gt;" in admin_msgs[-1]
    assert "x<y>" not in admin_msgs[-1]

    edit_texts: list[str] = []
    cb_approve = SimpleNamespace(
        data="approve_555",
        from_user=SimpleNamespace(id=999),
        bot=cb_bot,
        message=SimpleNamespace(
            text="👤 Имя: <a href=\"https://evil\">Phish</a>",
            edit_text=AsyncMock(side_effect=lambda t, **kw: edit_texts.append(t)),
        ),
        answer=AsyncMock(),
    )
    await start.on_approve_user(cb_approve, config=cfg)
    assert '&lt;a href="https://evil"&gt;Phish&lt;/a&gt;' in edit_texts[-1]
    assert '<a href="https://evil">' not in edit_texts[-1]

    cb_reject = SimpleNamespace(
        data="reject_555",
        from_user=SimpleNamespace(id=999),
        bot=cb_bot,
        message=SimpleNamespace(
            text="👤 Имя: <b>Reject</b> & <bad>",
            edit_text=AsyncMock(side_effect=lambda t, **kw: edit_texts.append(t)),
        ),
        answer=AsyncMock(),
    )
    await start.on_reject_user(cb_reject, config=cfg)
    assert "&lt;b&gt;Reject&lt;/b&gt; &amp; &lt;bad&gt;" in edit_texts[-1]
    assert "<bad>" not in edit_texts[-1]


async def test_rejected_user_cannot_rerequest_access(test_db):
    cfg = _make_config(admin_id=999)
    await test_db.add_user(333, "blocked", "Blocked User", status="rejected")

    cb_bot = SimpleNamespace(send_message=AsyncMock())
    cb = SimpleNamespace(
        data="request_access",
        from_user=SimpleNamespace(id=333, username="blocked", full_name="Blocked User"),
        bot=cb_bot,
        message=SimpleNamespace(edit_text=AsyncMock()),
        answer=AsyncMock(),
    )
    await start.on_request_access(cb, config=cfg)

    assert (await test_db.get_user(333))["status"] == "rejected"
    assert cb_bot.send_message.await_count == 0
    assert "отклонён" in cb.answer.await_args.args[0]


async def test_private_chat_middleware_blocks_groups_and_missing_sender(test_db, monkeypatch):
    cfg = _make_config(admin_id=999)
    storage = MemoryStorage()
    dp = Dispatcher(storage=storage)
    dp.workflow_data["config"] = cfg
    configure_dispatcher_middlewares(dp)
    routers = (start.router, admin.router, yt_handler.router, media.router)
    for r in routers:
        r._parent_router = None
        dp.include_router(r)

    bot = Bot(token="123456:TESTTOKEN")
    sent_texts: list[str] = []

    async def fake_make_request(bot_inst, method, timeout=None):
        text = getattr(method, "text", None)
        if text is not None:
            sent_texts.append(text)
        return TgMessage(
            message_id=len(sent_texts) + 1,
            date=datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc),
            chat=Chat(id=999, type="private"),
            text=text or "",
        )

    monkeypatch.setattr(bot.session, "make_request", fake_make_request)

    try:
        # 1. Group message from admin is dropped before any router executes
        await dp.feed_update(
            bot,
            Update(
                update_id=1,
                message=TgMessage(
                    message_id=1,
                    date=datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc),
                    chat=Chat(id=-100123, type="supergroup", title="Public Group"),
                    from_user=User(id=999, is_bot=False, first_name="Admin"),
                    text="/start",
                ),
            ),
        )
        assert sent_texts == []

        # 2. Message without from_user is dropped cleanly without crashing IsAdminFilter
        await dp.feed_update(
            bot,
            Update(
                update_id=2,
                message=TgMessage(
                    message_id=2,
                    date=datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc),
                    chat=Chat(id=999, type="private"),
                    from_user=None,
                    text="/stats",
                ),
            ),
        )
        assert sent_texts == []

        # 3. Private message from admin succeeds normally
        await dp.feed_update(
            bot,
            Update(
                update_id=3,
                message=TgMessage(
                    message_id=3,
                    date=datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc),
                    chat=Chat(id=999, type="private"),
                    from_user=User(id=999, is_bot=False, first_name="Admin"),
                    text="/start",
                ),
            ),
        )
        assert any("Привет, админ" in t for t in sent_texts)

        # 4. CallbackQuery in group chat and message=None are dropped; private InaccessibleMessage passes
        from aiogram.types import CallbackQuery, InaccessibleMessage

        callback_answers: list[str] = []

        async def fake_make_request_cb(bot_inst, method, timeout=None):
            text = getattr(method, "text", None)
            if text is not None:
                callback_answers.append(text)
            if method.__class__.__name__ == "AnswerCallbackQuery":
                return True
            return TgMessage(
                message_id=len(callback_answers) + 10,
                date=datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc),
                chat=Chat(id=999, type="private"),
                text=text or "",
            )

        monkeypatch.setattr(bot.session, "make_request", fake_make_request_cb)
        await test_db.add_user(700, "u700", "User 700", status="pending")

        # Group callback dropped
        await dp.feed_update(
            bot,
            Update(
                update_id=4,
                callback_query=CallbackQuery(
                    id="cb1",
                    from_user=User(id=700, is_bot=False, first_name="User"),
                    chat_instance="inst",
                    data="request_access",
                    message=TgMessage(
                        message_id=20,
                        date=datetime.datetime(2026, 12, 12, tzinfo=datetime.timezone.utc),
                        chat=Chat(id=-100123, type="supergroup", title="Public Group"),
                        text="hi",
                    ),
                ),
            ),
        )
        # Inline (message=None) callback dropped
        await dp.feed_update(
            bot,
            Update(
                update_id=5,
                callback_query=CallbackQuery(
                    id="cb2",
                    from_user=User(id=700, is_bot=False, first_name="User"),
                    chat_instance="inst",
                    data="request_access",
                    message=None,
                ),
            ),
        )
        assert callback_answers == []

        # Private InaccessibleMessage (>48h) callback passes through middleware to handler
        await dp.feed_update(
            bot,
            Update(
                update_id=6,
                callback_query=CallbackQuery(
                    id="cb3",
                    from_user=User(id=700, is_bot=False, first_name="User"),
                    chat_instance="inst",
                    data="request_access",
                    message=InaccessibleMessage(
                        chat=Chat(id=700, type="private"),
                        message_id=21,
                    ),
                ),
            ),
        )
        assert any("уже отправили запрос" in t for t in callback_answers)
    finally:
        for r in routers:
            r._parent_router = None
        await bot.session.close()


async def test_download_telegram_file_uses_unique_paths_and_cleans_up_on_error(monkeypatch, tmp_path):
    monkeypatch.setattr(media, "TEMP_DIR", tmp_path)

    async def fake_download(file, destination):
        Path(destination).write_bytes(b"audio-data")

    fake_bot = SimpleNamespace(
        get_file=AsyncMock(return_value=SimpleNamespace(file_path="voice/a.ogg")),
        download=AsyncMock(side_effect=fake_download),
    )

    p1, _ = await media._download_telegram_file(fake_bot, "SAME_FILE_ID", suffix=".ogg")
    p2, _ = await media._download_telegram_file(fake_bot, "SAME_FILE_ID", suffix=".ogg")
    assert p1 != p2
    assert Path(p1).exists() and Path(p2).exists()
    Path(p1).unlink()
    Path(p2).unlink()

    # Empty (0-byte) download deletes the temp file before raising
    async def empty_download(file, destination):
        Path(destination).write_bytes(b"")

    fake_bot.download = AsyncMock(side_effect=empty_download)
    with pytest.raises(RuntimeError, match="empty"):
        await media._download_telegram_file(fake_bot, "EMPTY_ID", suffix=".ogg")
    assert list(tmp_path.iterdir()) == []


async def test_process_media_handles_silent_audio_without_crash(test_db, monkeypatch, tmp_path):
    cfg = _make_config(admin_id=999)
    await test_db.add_user(100, "u", "User", status="approved")

    in_file = tmp_path / "in.ogg"
    wav_file = tmp_path / "out.wav"
    in_file.write_bytes(b"ogg")
    wav_file.write_bytes(b"wav")

    monkeypatch.setattr(media, "get_audio_duration", AsyncMock(return_value=12.0))
    monkeypatch.setattr(media, "extract_audio", AsyncMock(return_value=str(wav_file)))
    monkeypatch.setattr(
        media,
        "transcribe_audio",
        AsyncMock(return_value=TranscriptionResult(text="", utterances=[], language="", speakers_count=0)),
    )
    monkeypatch.setattr(
        "bot.services.formatter.get_openrouter_balance",
        AsyncMock(return_value={"remaining": 5.0}),
    )
    format_spy = AsyncMock()
    monkeypatch.setattr(media, "format_with_llm", format_spy)

    replies: list[str] = []
    msg = SimpleNamespace(
        from_user=SimpleNamespace(id=100),
        chat=SimpleNamespace(id=100),
        bot=SimpleNamespace(),
        answer=AsyncMock(side_effect=lambda t, **kw: replies.append(t)),
    )

    await media._process_media(msg, str(in_file), "silent<bad>&1.ogg", "voice", 1024, 0.2, config=cfg)

    row = await test_db.get_transcription(1)
    assert row["status"] == "completed"
    assert format_spy.await_count == 0
    assert any("Речь в аудио не обнаружена" in r for r in replies)
    assert any("silent&lt;bad&gt;&amp;1.ogg" in r for r in replies)
    assert all("silent<bad>&1.ogg" not in r for r in replies)
    assert not in_file.exists()
    assert not wav_file.exists()

    # RuntimeError text with HTML angle brackets is also escaped in user reply
    in_file2 = tmp_path / "err.ogg"
    in_file2.write_bytes(b"ogg")
    monkeypatch.setattr(media, "extract_audio", AsyncMock(side_effect=RuntimeError("codec <bad> & fail")))
    replies.clear()
    await media._process_media(msg, str(in_file2), "a<b.ogg", "voice", 100, 0.1, config=cfg)
    assert any("codec &lt;bad&gt; &amp; fail" in r for r in replies)
    assert all("codec <bad>" not in r for r in replies)
