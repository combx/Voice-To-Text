"""Tests for speaker-naming FSM dialog, callbacks, routing, races, and translation."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot, Dispatcher
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import Chat, Document, InaccessibleMessage, Message as TgMessage, Update, User

import bot.handlers.admin as admin_handler
import bot.handlers.media as media
import bot.handlers.start as start_handler
from bot.config import AppConfig, AssemblyAIConfig, BotConfig, Config, OpenRouterConfig
from bot.database.db import Database
from bot.services.formatter import FormattedResult
from bot.services.transcriber import TranscriptionResult, Utterance


def _make_config(admin_id: int = 999) -> Config:
    return Config(
        bot=BotConfig(token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11", admin_id=admin_id),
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


@pytest.fixture
async def test_db(tmp_path, monkeypatch):
    database = Database(db_path=tmp_path / "bot.db")
    await database.init()
    await database.add_user(100, "owner", "Owner User", status="approved")
    await database.add_user(200, "other", "Other Approved", status="approved")
    await database.add_user(300, "revoked", "Revoked User", status="rejected")

    monkeypatch.setattr("bot.database.db.get_db", lambda: database)
    monkeypatch.setattr("bot.services.auth.get_db", lambda: database)
    monkeypatch.setattr(media, "get_db", lambda: database)
    return database


def _make_fsm(user_id: int = 100, chat_id: int | None = None, storage=None) -> FSMContext:
    store = storage or MemoryStorage()
    return FSMContext(
        storage=store,
        key=StorageKey(bot_id=1, chat_id=chat_id or user_id, user_id=user_id),
    )


def _make_bot(sent_messages: list | None = None, sent_docs: list | None = None) -> SimpleNamespace:
    sent_messages = sent_messages if sent_messages is not None else []
    sent_docs = sent_docs if sent_docs is not None else []
    msg_counter = [100]

    async def fake_send_message(chat_id, text, reply_markup=None, **kwargs):
        msg_counter[0] += 1
        sent = SimpleNamespace(
            chat=SimpleNamespace(id=chat_id),
            message_id=msg_counter[0],
            text=text,
            reply_markup=reply_markup,
            edit_text=AsyncMock(),
            delete=AsyncMock(),
        )
        sent_messages.append(sent)
        return sent

    async def fake_send_document(chat_id, document, caption=None, **kwargs):
        doc_text = Path(document.path).read_text(encoding="utf-8")
        sent_docs.append(
            {
                "chat_id": chat_id,
                "filename": document.filename,
                "path": document.path,
                "content": doc_text,
                "caption": caption,
            }
        )
        return SimpleNamespace(message_id=msg_counter[0] + 1)

    return SimpleNamespace(
        sent_messages=sent_messages,
        sent_docs=sent_docs,
        send_message=AsyncMock(side_effect=fake_send_message),
        send_document=AsyncMock(side_effect=fake_send_document),
        edit_message_reply_markup=AsyncMock(),
    )


def _make_message(
    user_id: int = 100,
    text: str = "",
    bot=None,
    sent_messages: list | None = None,
):
    b = bot or _make_bot(sent_messages=sent_messages)
    msgs = sent_messages if sent_messages is not None else b.sent_messages

    async def fake_answer(content, reply_markup=None, **kwargs):
        return await b.send_message(chat_id=user_id, text=content, reply_markup=reply_markup)

    return SimpleNamespace(
        from_user=SimpleNamespace(id=user_id, username="owner", full_name="Owner User"),
        chat=SimpleNamespace(id=user_id),
        text=text,
        bot=b,
        answer=AsyncMock(side_effect=fake_answer),
        answer_document=AsyncMock(),
        _sent_messages=msgs,
    )


def _make_callback(data: str, user_id: int = 100, bot=None, message=None):
    b = bot or _make_bot()
    msg = message if message is not None else SimpleNamespace(chat=SimpleNamespace(id=user_id))
    return SimpleNamespace(
        data=data,
        from_user=SimpleNamespace(id=user_id),
        bot=b,
        message=msg,
        answer=AsyncMock(),
    )


def _button_callbacks(markup) -> list[tuple[str, str]]:
    if markup is None:
        return []
    return [
        (btn.text, btn.callback_data)
        for row in markup.inline_keyboard
        for btn in row
    ]


def test_build_transcription_keyboard_respects_speakers_count_and_language():
    ru_single = _button_callbacks(media.build_transcription_keyboard(1, "ru", speakers_count=1))
    assert ru_single == [("📋 Решения и задачи", "action_items:1")]

    en_single = _button_callbacks(media.build_transcription_keyboard(1, "en", speakers_count=1))
    assert en_single == [
        ("📋 Решения и задачи", "action_items:1"),
        ("🇷🇺 Перевести на русский", "translate_1"),
    ]

    ru_multi = _button_callbacks(media.build_transcription_keyboard(5, "ru", speakers_count=2))
    assert ru_multi == [
        ("🏷 Назвать спикеров", "rename_start:5"),
        ("📋 Решения и задачи", "action_items:5"),
    ]

    en_multi_renamed = _button_callbacks(
        media.build_transcription_keyboard(5, "en", speakers_count=3, has_custom_names=True)
    )
    assert en_multi_renamed == [
        ("🏷 Изменить имена", "rename_start:5"),
        ("📋 Решения и задачи", "action_items:5"),
        ("🇷🇺 Перевести на русский", "translate_5"),
    ]


async def test_process_media_saves_formatted_text_before_sending_rename_button(
    test_db, monkeypatch, tmp_path
):
    input_file = tmp_path / "call.ogg"
    input_file.write_bytes(b"ogg")
    wav_file = tmp_path / "call.wav"
    wav_file.write_bytes(b"wav")

    monkeypatch.setattr(media, "get_audio_duration", AsyncMock(return_value=12.0))
    monkeypatch.setattr(media, "extract_audio", AsyncMock(return_value=str(wav_file)))
    monkeypatch.setattr(
        media,
        "transcribe_audio",
        AsyncMock(
            return_value=TranscriptionResult(
                text="Hi. Hello.",
                utterances=[
                    Utterance(speaker="A", text="Hi.", start_ms=0, end_ms=1000),
                    Utterance(speaker="B", text="Hello.", start_ms=2000, end_ms=3000),
                ],
                language="en",
                speakers_count=2,
            )
        ),
    )
    monkeypatch.setattr(media, "_get_models", AsyncMock(return_value=["openai/gpt-4o-mini"]))
    monkeypatch.setattr(media, "detect_speaker_names", AsyncMock(return_value={}))
    monkeypatch.setattr(
        media,
        "format_with_llm",
        AsyncMock(
            return_value=FormattedResult(
                formatted_text="🔵 Speaker 1 [00:00]\nHi.\n\n🟢 Speaker 2 [00:02]\nHello.",
                model_used="openai/gpt-4o-mini",
            )
        ),
    )
    monkeypatch.setattr(
        "bot.services.formatter.get_openrouter_balance",
        AsyncMock(return_value={"remaining": 10.0}),
    )

    observed = []
    msg = _make_message(user_id=100)
    orig_answer = msg.answer.side_effect

    async def spy_answer(content, reply_markup=None, **kwargs):
        if reply_markup is not None:
            record = await test_db.get_transcription(1)
            observed.append((record["formatted_text"], _button_callbacks(reply_markup)))
        return await orig_answer(content, reply_markup=reply_markup, **kwargs)

    msg.answer = AsyncMock(side_effect=spy_answer)

    await media._process_media(
        msg, str(input_file), "call.ogg", "voice", 100, 0.1, config=_make_config()
    )

    assert len(observed) == 1
    saved_formatted, buttons = observed[0]
    assert saved_formatted is not None
    assert "🔵 Speaker 1 [00:00]" in saved_formatted
    assert buttons == [
        ("🏷 Назвать спикеров", "rename_start:1"),
        ("📋 Решения и задачи", "action_items:1"),
        ("🇷🇺 Перевести на русский", "translate_1"),
    ]


async def test_step_by_step_naming_validation_txt_export_and_rerename(
    test_db, monkeypatch, tmp_path
):
    monkeypatch.setattr(media, "TEMP_DIR", tmp_path)
    cfg = _make_config()
    bot = _make_bot()
    state = _make_fsm(user_id=100)

    tid = await test_db.add_transcription(100, "meeting.mp3", "audio", 120.0)
    await test_db.complete_transcription(tid, language="en", speakers_count=2)
    raw = "🔵 Speaker 1 [00:00]\nHello <team> & friends!\n\n🟢 Speaker 2 [00:10]\nWelcome!"
    long_body = (
        "📝 Transcription\n━━━━━━━━━━━━━━━━━━\n"
        "🔵 Speaker 1 [00:00]\n" + ("Long discussion segment. " * 170) + "\n\n"
        "🟢 Speaker 2 [00:10]\nAgreed with Speaker 1."
    )
    await test_db.save_raw_text(tid, raw)
    await test_db.save_formatted_text(tid, long_body)

    # 1. Start dialog (even from an InaccessibleMessage >48h old!)
    old_msg = InaccessibleMessage(
        chat=Chat(id=100, type="private"),
        message_id=42,
        date=0,
    )
    cb_start = _make_callback(f"rename_start:{tid}", user_id=100, bot=bot, message=old_msg)
    await media.handle_rename_start(cb_start, state, config=cfg)

    assert await state.get_state() == media.SpeakerNamingStates.waiting_for_name.state
    assert "Кто 🔵 Спикер 1?" in bot.sent_messages[-1].text
    assert "💬 «Hello &lt;team&gt; &amp; friends!»" in bot.sent_messages[-1].text
    assert _button_callbacks(bot.sent_messages[-1].reply_markup) == [
        ("⏭ Пропустить", f"rename_skip:{tid}:1"),
        ("❌ Отмена", f"rename_cancel:{tid}"),
    ]

    # 2. Invalid name stays on step 1
    await media.handle_rename_text_input(
        _make_message(user_id=100, text="x" * 51, bot=bot), state, config=cfg
    )
    assert (await state.get_data())["current_step"] == 1
    assert "Максимум — 50" in bot.sent_messages[-1].text

    # 3. Valid name with HTML chars advances to step 2 and clears prompt 1 keyboard
    await media.handle_rename_text_input(
        _make_message(user_id=100, text="Иван <PM>", bot=bot), state, config=cfg
    )
    assert (await state.get_data())["current_step"] == 2
    assert "Кто 🟢 Спикер 2?" in bot.sent_messages[-1].text
    assert bot.edit_message_reply_markup.await_count >= 1

    # 4. Skip speaker 2 -> finalizes, saves raw DB, sends HTML chunks + raw .txt
    before_chunks = len(bot.sent_messages)
    cb_skip2 = _make_callback(f"rename_skip:{tid}:2", user_id=100, bot=bot)
    await media.handle_rename_skip(cb_skip2, state, config=cfg)

    assert await state.get_state() is None
    saved = await test_db.get_transcription(tid)
    assert saved["speaker_names"] == {"1": "Иван <PM>"}

    combined_tg = "\n".join(m.text for m in bot.sent_messages[before_chunks:])
    assert "🔵 Иван &lt;PM&gt; [00:00]" in combined_tg
    assert "Agreed with Иван &lt;PM&gt;." in combined_tg
    assert _button_callbacks(bot.sent_messages[-1].reply_markup) == [
        ("🏷 Изменить имена", f"rename_start:{tid}"),
        ("📋 Решения и задачи", f"action_items:{tid}"),
        ("🇷🇺 Перевести на русский", f"translate_{tid}"),
    ]

    assert len(bot.sent_docs) == 1
    assert bot.sent_docs[0]["filename"] == "meeting.mp3_расшифровка.txt"
    assert "🔵 Иван <PM> [00:00]" in bot.sent_docs[0]["content"]
    assert "&lt;" not in bot.sent_docs[0]["content"]
    assert not Path(bot.sent_docs[0]["path"]).exists()

    # 5. Re-rename shows '(сейчас: Иван &lt;PM&gt;)', skipping keeps it, naming speaker 2 updates
    bot.sent_messages.clear()
    await media.handle_rename_start(cb_start, state, config=cfg)
    assert "(сейчас: Иван &lt;PM&gt;)" in bot.sent_messages[-1].text

    await media.handle_rename_skip(
        _make_callback(f"rename_skip:{tid}:1", user_id=100, bot=bot), state, config=cfg
    )
    await media.handle_rename_text_input(
        _make_message(user_id=100, text="Мария", bot=bot), state, config=cfg
    )

    saved2 = await test_db.get_transcription(tid)
    assert saved2["speaker_names"] == {"1": "Иван <PM>", "2": "Мария"}


async def test_dialog_switch_stale_id_double_tap_and_legacy_fallback(test_db):
    cfg = _make_config()
    bot = _make_bot()
    state = _make_fsm(user_id=100)

    tid_a = await test_db.add_transcription(100, "a.ogg", "voice", 30.0)
    await test_db.complete_transcription(tid_a, language="ru", speakers_count=2)
    await test_db.save_raw_text(tid_a, "🔵 Спикер 1 [00:00]\nА\n\n🟢 Спикер 2 [00:02]\nБ")
    await test_db.save_formatted_text(tid_a, "🔵 Спикер 1 [00:00]\nА\n\n🟢 Спикер 2 [00:02]\nБ")

    # Legacy pre-feature record: raw_text populated, formatted_text is NULL
    tid_b = await test_db.add_transcription(100, "legacy.ogg", "voice", 30.0)
    await test_db.complete_transcription(tid_b, language="ru", speakers_count=2)
    await test_db.save_raw_text(tid_b, "🔵 Спикер 1 [00:00]\nЛегаси 1\n\n🟢 Спикер 2 [00:04]\nЛегаси 2")

    # Single-speaker record must be rejected
    tid_single = await test_db.add_transcription(100, "mono.ogg", "voice", 10.0)
    await test_db.complete_transcription(tid_single, language="ru", speakers_count=1)
    await test_db.save_raw_text(tid_single, "🔵 Спикер 1 [00:00]\nОдин")
    cb_single = _make_callback(f"rename_start:{tid_single}", user_id=100, bot=bot)
    await media.handle_rename_start(cb_single, state, config=cfg)
    assert cb_single.answer.await_args.kwargs["show_alert"] is True
    assert await state.get_state() is None

    # Start A, enter draft name for step 1, then switch to B -> A draft discarded & keyboard removed
    await media.handle_rename_start(
        _make_callback(f"rename_start:{tid_a}", user_id=100, bot=bot), state, config=cfg
    )
    await media.handle_rename_text_input(
        _make_message(user_id=100, text="Черновик А", bot=bot), state, config=cfg
    )
    a_prompt_id = (await state.get_data())["prompt_message_id"]

    await media.handle_rename_start(
        _make_callback(f"rename_start:{tid_b}", user_id=100, bot=bot), state, config=cfg
    )
    assert (await test_db.get_transcription(tid_a))["speaker_names"] == {}
    assert (await state.get_data())["transcription_id"] == tid_b
    assert (await state.get_data())["current_step"] == 1
    assert any(
        call.kwargs.get("message_id") == a_prompt_id
        for call in bot.edit_message_reply_markup.await_args_list
    )

    # Stale callbacks for A while B is active must be rejected without touching B
    stale_skip_a = _make_callback(f"rename_skip:{tid_a}:1", user_id=100, bot=bot)
    await media.handle_rename_skip(stale_skip_a, state, config=cfg)
    assert stale_skip_a.answer.await_args.kwargs["show_alert"] is True
    assert (await state.get_data())["transcription_id"] == tid_b

    stale_cancel_a = _make_callback(f"rename_cancel:{tid_a}", user_id=100, bot=bot)
    await media.handle_rename_cancel(stale_cancel_a, state, config=cfg)
    assert stale_cancel_a.answer.await_args.kwargs["show_alert"] is True
    assert await state.get_state() == media.SpeakerNamingStates.waiting_for_name.state

    # Concurrent double-tap on rename_skip:{tid_b}:1 must advance only once
    async def yielding_edit(**kwargs):
        await asyncio.sleep(0)

    bot.edit_message_reply_markup = AsyncMock(side_effect=yielding_edit)
    cb_tap1 = _make_callback(f"rename_skip:{tid_b}:1", user_id=100, bot=bot)
    cb_tap2 = _make_callback(f"rename_skip:{tid_b}:1", user_id=100, bot=bot)
    await asyncio.gather(
        media.handle_rename_skip(cb_tap1, state, config=cfg),
        media.handle_rename_skip(cb_tap2, state, config=cfg),
    )
    alerts = [
        cb.answer.await_args.kwargs.get("show_alert", False)
        for cb in (cb_tap1, cb_tap2)
    ]
    assert sorted(alerts) == [False, True]
    assert (await state.get_data())["current_step"] == 2

    # Finish legacy B by naming speaker 2 -> falls back cleanly to raw_text
    await media.handle_rename_text_input(
        _make_message(user_id=100, text="Ольга", bot=bot), state, config=cfg
    )
    assert await state.get_state() is None
    assert (await test_db.get_transcription(tid_b))["speaker_names"] == {"2": "Ольга"}
    assert "🟢 Ольга [00:04]" in bot.sent_messages[-1].text


async def test_skip_all_and_cancel_callbacks_leave_db_unchanged(test_db):
    cfg = _make_config()
    bot = _make_bot()
    state = _make_fsm(user_id=100)

    tid = await test_db.add_transcription(100, "c.ogg", "voice", 30.0)
    await test_db.complete_transcription(tid, language="ru", speakers_count=2)
    await test_db.save_raw_text(tid, "🔵 Спикер 1 [00:00]\nА\n\n🟢 Спикер 2 [00:02]\nБ")
    await test_db.save_formatted_text(tid, "🔵 Спикер 1 [00:00]\nА\n\n🟢 Спикер 2 [00:02]\nБ")

    # Skip all without changes -> "Имена не изменены." without resending transcript
    await media.handle_rename_start(
        _make_callback(f"rename_start:{tid}", user_id=100, bot=bot), state, config=cfg
    )
    await media.handle_rename_skip(
        _make_callback(f"rename_skip:{tid}:1", user_id=100, bot=bot), state, config=cfg
    )
    await media.handle_rename_skip(
        _make_callback(f"rename_skip:{tid}:2", user_id=100, bot=bot), state, config=cfg
    )
    assert await state.get_state() is None
    assert bot.sent_messages[-1].text == "Имена не изменены."
    assert (await test_db.get_transcription(tid))["speaker_names"] == {}

    # Cancel after entering draft name -> discards draft and handles concurrent double-tap
    await media.handle_rename_start(
        _make_callback(f"rename_start:{tid}", user_id=100, bot=bot), state, config=cfg
    )
    await media.handle_rename_text_input(
        _make_message(user_id=100, text="Черновик", bot=bot), state, config=cfg
    )

    async def yielding_edit(**kwargs):
        await asyncio.sleep(0)

    bot.edit_message_reply_markup = AsyncMock(side_effect=yielding_edit)
    cb_c1 = _make_callback(f"rename_cancel:{tid}", user_id=100, bot=bot)
    cb_c2 = _make_callback(f"rename_cancel:{tid}", user_id=100, bot=bot)
    await asyncio.gather(
        media.handle_rename_cancel(cb_c1, state, config=cfg),
        media.handle_rename_cancel(cb_c2, state, config=cfg),
    )
    assert sorted(cb.answer.await_args.kwargs.get("show_alert", False) for cb in (cb_c1, cb_c2)) == [
        False,
        True,
    ]
    assert await state.get_state() is None
    assert (await test_db.get_transcription(tid))["speaker_names"] == {}


async def test_dispatcher_routing_for_commands_non_admin_fallthrough_and_media(test_db, monkeypatch):
    """Exercise real aiogram Dispatcher router order (start -> admin -> media) and IsAdminFilter."""
    cfg = _make_config(admin_id=999)
    storage = MemoryStorage()
    dp = Dispatcher(storage=storage)
    dp.workflow_data["config"] = cfg
    dp.include_router(start_handler.router)
    dp.include_router(admin_handler.router)
    dp.include_router(media.router)

    monkeypatch.setattr(
        "bot.services.formatter.get_openrouter_balance",
        AsyncMock(return_value={"remaining": 5.0}),
    )

    # Intercept session.make_request so Dispatcher runs real router/filter/FSM wiring offline
    bot = Bot(token=cfg.bot.token)
    sent_texts: list[str] = []

    async def fake_make_request(bot_inst, method, timeout=None):
        if method.__class__.__name__ == "SendMessage":
            sent_texts.append(method.text)
            return TgMessage(
                message_id=900,
                date=datetime.now(timezone.utc),
                chat=Chat(id=method.chat_id, type="private"),
                text=method.text,
            )
        return True

    monkeypatch.setattr(bot.session, "make_request", fake_make_request)

    try:
        async def _seed_active_fsm(user_id: int) -> FSMContext:
            ctx = FSMContext(
                storage=storage,
                key=StorageKey(bot_id=bot.id, chat_id=user_id, user_id=user_id),
            )
            await ctx.set_state(media.SpeakerNamingStates.waiting_for_name)
            await ctx.set_data(
                {
                    "transcription_id": 1,
                    "current_step": 1,
                    "speakers_count": 2,
                    "draft_names": {},
                    "initial_names": {},
                    "snippets": {},
                    "prompt_chat_id": user_id,
                    "prompt_message_id": 50,
                }
            )
            return ctx

        update_id = [1]

        def _text_update(user_id: int, text: str) -> Update:
            update_id[0] += 1
            return Update(
                update_id=update_id[0],
                message=TgMessage(
                    message_id=update_id[0],
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=user_id, type="private"),
                    from_user=User(id=user_id, is_bot=False, first_name="U"),
                    text=text,
                ),
            )

        # 1. Non-admin /stats falls through IsAdminFilter -> cancels FSM instead of saving "/stats"
        ctx_user = await _seed_active_fsm(100)
        sent_texts.clear()
        await dp.feed_update(bot, _text_update(100, "/stats"))
        assert await ctx_user.get_state() is None
        assert any("отменено" in t for t in sent_texts)

        # 2. Unknown /cancel cancels FSM instead of saving "/cancel"
        ctx_user = await _seed_active_fsm(100)
        sent_texts.clear()
        await dp.feed_update(bot, _text_update(100, "/cancel"))
        assert await ctx_user.get_state() is None
        assert any("отменено" in t for t in sent_texts)

        # 3. /llmode clears FSM and executes normally
        ctx_user = await _seed_active_fsm(100)
        sent_texts.clear()
        await dp.feed_update(bot, _text_update(100, "/llmode"))
        assert await ctx_user.get_state() is None
        assert any("Текущий режим" in t for t in sent_texts)

        # 4. Admin /stats (user 999) clears FSM and executes cmd_stats
        ctx_admin = await _seed_active_fsm(999)
        sent_texts.clear()
        await dp.feed_update(bot, _text_update(999, "/stats"))
        assert await ctx_admin.get_state() is None
        assert any("Статистика бота" in t for t in sent_texts)

        # 5. Incoming media (document) clears active FSM
        ctx_user = await _seed_active_fsm(100)
        update_id[0] += 1
        doc_update = Update(
            update_id=update_id[0],
            message=TgMessage(
                message_id=update_id[0],
                date=datetime.now(timezone.utc),
                chat=Chat(id=100, type="private"),
                from_user=User(id=100, is_bot=False, first_name="U"),
                document=Document(file_id="doc1", file_unique_id="u1", file_name="notes.pdf"),
            ),
        )
        await dp.feed_update(bot, doc_update)
        assert await ctx_user.get_state() is None
    finally:
        await bot.session.close()


async def test_expired_transcription_on_start_and_mid_dialog_does_not_persist_names(test_db):
    cfg = _make_config()
    bot = _make_bot()
    state = _make_fsm(user_id=100)

    # Expired before start
    expired_id = await test_db.add_transcription(100, "old.ogg", "voice", 30.0)
    await test_db.complete_transcription(expired_id, language="ru", speakers_count=2)
    await media.handle_rename_start(
        _make_callback(f"rename_start:{expired_id}", user_id=100, bot=bot),
        state,
        config=cfg,
    )
    assert await state.get_state() is None
    assert "180 дней" in bot.sent_messages[-1].text

    # Expires mid-dialog (background cleanup race)
    race_id = await test_db.add_transcription(100, "race.ogg", "voice", 30.0)
    await test_db.complete_transcription(race_id, language="ru", speakers_count=2)
    await test_db.save_raw_text(race_id, "🔵 Спикер 1 [00:00]\nА\n\n🟢 Спикер 2 [00:02]\nБ")
    await test_db.save_formatted_text(race_id, "🔵 Спикер 1 [00:00]\nА\n\n🟢 Спикер 2 [00:02]\nБ")

    await media.handle_rename_start(
        _make_callback(f"rename_start:{race_id}", user_id=100, bot=bot),
        state,
        config=cfg,
    )
    await media.handle_rename_text_input(
        _make_message(user_id=100, text="Иван", bot=bot),
        state,
        config=cfg,
    )
    await test_db.save_raw_text(race_id, None)
    await test_db.save_formatted_text(race_id, None)

    await media.handle_rename_skip(
        _make_callback(f"rename_skip:{race_id}:2", user_id=100, bot=bot),
        state,
        config=cfg,
    )
    assert await state.get_state() is None
    assert "180 дней" in bot.sent_messages[-1].text
    assert (await test_db.get_transcription(race_id))["speaker_names"] == {}


async def test_authorization_admin_access_and_translation_with_saved_names(test_db, monkeypatch):
    cfg = _make_config(admin_id=999)
    bot = _make_bot()

    tid = await test_db.add_transcription(100, "en_call.mp3", "audio", 60.0)
    await test_db.complete_transcription(tid, language="en", speakers_count=2)
    await test_db.save_raw_text(tid, "🔵 Speaker 1 [00:00]\nHello!\n\n🟢 Speaker 2 [00:05]\nHi!")
    await test_db.save_formatted_text(tid, "🔵 Speaker 1 [00:00]\nHello!\n\n🟢 Speaker 2 [00:05]\nHi!")
    await test_db.save_speaker_names(tid, {"1": "Иван <PM>"})

    # Non-owner approved user (200) and revoked user (300) are blocked on rename and translate
    for uid in (200, 300):
        st = _make_fsm(user_id=uid)
        cb_r = _make_callback(f"rename_start:{tid}", user_id=uid, bot=bot)
        await media.handle_rename_start(cb_r, st, config=cfg)
        assert cb_r.answer.await_args.kwargs["show_alert"] is True
        assert await st.get_state() is None

        cb_t = _make_callback(f"translate_{tid}", user_id=uid, bot=bot)
        await media.handle_translate_callback(cb_t, config=cfg)
        assert cb_t.answer.await_args.kwargs["show_alert"] is True

    # ADMIN_ID (999, absent from users table) can rename & translate another user's transcription
    admin_state = _make_fsm(user_id=999)
    await media.handle_rename_start(
        _make_callback(f"rename_start:{tid}", user_id=999, bot=bot),
        admin_state,
        config=cfg,
    )
    assert await admin_state.get_state() == media.SpeakerNamingStates.waiting_for_name.state

    captured_inputs = []

    async def fake_llm(text, **kwargs):
        captured_inputs.append(text)
        return FormattedResult(
            formatted_text="🔵 Иван <PM> [00:00]\nПривет & добро пожаловать!",
            model_used="openai/gpt-4o-mini",
        )

    monkeypatch.setattr(media, "format_with_llm", fake_llm)

    # Admin translates owner's transcription from an InaccessibleMessage (>48h)
    old_msg = InaccessibleMessage(chat=Chat(id=999, type="private"), message_id=7, date=0)
    await media.handle_translate_callback(
        _make_callback(f"translate_{tid}", user_id=999, bot=bot, message=old_msg),
        config=cfg,
    )
    assert len(captured_inputs) == 1
    assert "🔵 Иван <PM> [00:00]" in captured_inputs[0]
    assert "🔵 Иван &lt;PM&gt; [00:00]\nПривет &amp; добро пожаловать!" in bot.sent_messages[-1].text

    # Expired transcription on translate_ does not flicker "Перевожу..." status
    expired_tid = await test_db.add_transcription(100, "exp.mp3", "audio", 10.0)
    await test_db.complete_transcription(expired_tid, language="en", speakers_count=2)
    bot.sent_messages.clear()
    await media.handle_translate_callback(
        _make_callback(f"translate_{expired_tid}", user_id=100, bot=bot),
        config=cfg,
    )
    assert len(bot.sent_messages) == 1
    assert "180 дней" in bot.sent_messages[0].text

    # Send failure after status_msg.delete() does NOT attempt to edit deleted status_msg
    failing_status = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
    call_num = [0]
    fallback_errors = []

    async def flaky_send(chat_id, text, **kwargs):
        call_num[0] += 1
        if call_num[0] == 1:
            return failing_status
        if call_num[0] == 2:
            raise RuntimeError("telegram send failed")
        fallback_errors.append(text)
        return SimpleNamespace()

    flaky_bot = SimpleNamespace(send_message=AsyncMock(side_effect=flaky_send))
    cb_err = _make_callback(f"translate_{tid}", user_id=100, bot=flaky_bot)
    await media.handle_translate_callback(cb_err, config=cfg)

    failing_status.delete.assert_awaited_once()
    failing_status.edit_text.assert_not_awaited()
    assert any("не удалось выполнить перевод" in e for e in fallback_errors)
