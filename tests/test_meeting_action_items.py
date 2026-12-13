"""Tests for pre-publish speaker-name detection, FSM source/clear, and action-items callback."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import Chat, InaccessibleMessage

from bot.config import AppConfig, AssemblyAIConfig, BotConfig, Config, OpenRouterConfig
from bot.database.db import Database
from bot.handlers import media
from bot.services import formatter
from bot.services.formatter import ActionItemsResult, FormattedResult
from bot.services.transcriber import (
    TranscriptionResult,
    Utterance,
    extract_meaningful_text,
    filter_ai_speaker_names,
)


def _make_config(admin_id: int = 999, openrouter_key: str = "or-test-key") -> Config:
    return Config(
        bot=BotConfig(token="123456:TESTTOKEN", admin_id=admin_id),
        assemblyai=AssemblyAIConfig(api_key="aai"),
        openrouter=OpenRouterConfig(api_key=openrouter_key, models=["m1:free", "m2:free"]),
        app=AppConfig(
            max_audio_duration=7200,
            max_file_size=20 * 1024 * 1024,
            log_level="INFO",
            assemblyai_initial_balance=50.0,
            assemblyai_rate_per_hour=0.17,
        ),
    )


def _make_bot():
    sent_messages = []
    sent_docs = []

    async def send_message(chat_id, text, reply_markup=None, **kwargs):
        msg = SimpleNamespace(
            chat=SimpleNamespace(id=chat_id),
            message_id=len(sent_messages) + 100,
            text=text,
            reply_markup=reply_markup,
            edit_text=AsyncMock(),
            delete=AsyncMock(),
        )
        sent_messages.append(msg)
        return msg

    async def send_document(chat_id, document, caption=None, **kwargs):
        path = Path(document.path)
        sent_docs.append(
            {
                "chat_id": chat_id,
                "filename": document.filename,
                "caption": caption,
                "content": path.read_text(encoding="utf-8") if path.exists() else None,
                "path": str(path),
            }
        )
        return SimpleNamespace(message_id=len(sent_docs) + 500)

    return SimpleNamespace(
        id=42,
        send_message=AsyncMock(side_effect=send_message),
        send_document=AsyncMock(side_effect=send_document),
        edit_message_reply_markup=AsyncMock(),
        sent_messages=sent_messages,
        sent_docs=sent_docs,
    )


def _make_fsm(user_id: int = 100, chat_id: int = 100) -> FSMContext:
    storage = MemoryStorage()
    return FSMContext(storage=storage, key=StorageKey(bot_id=42, chat_id=chat_id, user_id=user_id))


def _make_callback(data: str, user_id: int = 100, chat_id: int = 100, bot=None, message=None):
    bot = bot or _make_bot()
    if message is None:
        message = SimpleNamespace(chat=SimpleNamespace(id=chat_id), message_id=50)
    return SimpleNamespace(
        data=data,
        from_user=SimpleNamespace(id=user_id, username="u", full_name="User"),
        message=message,
        bot=bot,
        answer=AsyncMock(),
    )


def _make_message(user_id: int = 100, chat_id: int = 100, text: str | None = None, bot=None):
    bot = bot or _make_bot()
    answered = []

    async def answer(content, reply_markup=None, **kwargs):
        return await bot.send_message(chat_id, content, reply_markup=reply_markup)

    async def answer_document(document, caption=None, **kwargs):
        return await bot.send_document(chat_id, document, caption=caption)

    msg = SimpleNamespace(
        from_user=SimpleNamespace(id=user_id, username="u", full_name="User"),
        chat=SimpleNamespace(id=chat_id),
        text=text,
        bot=bot,
        answer=AsyncMock(side_effect=answer),
        answer_document=AsyncMock(side_effect=answer_document),
        answered=answered,
    )
    return msg


def _button_callbacks(markup) -> list[tuple[str, str]]:
    if markup is None:
        return []
    return [
        (btn.text, btn.callback_data)
        for row in markup.inline_keyboard
        for btn in row
    ]


@pytest.fixture
async def test_db(tmp_path, monkeypatch):
    database = Database(tmp_path / "test.db")
    await database.init()
    await database.add_user(100, "owner", "Owner User", status="approved")
    await database.add_user(200, "other", "Other User", status="approved")
    monkeypatch.setattr("bot.database.db.get_db", lambda: database)
    monkeypatch.setattr("bot.services.auth.get_db", lambda: database)
    monkeypatch.setattr("bot.handlers.media.get_db", lambda: database)
    media._active_action_items_requests.clear()
    return database


@pytest.fixture(autouse=True)
def reset_formatter_cache(monkeypatch):
    monkeypatch.setattr(formatter, "_cached_free_models", [])
    monkeypatch.setattr(formatter, "_cached_free_models_expires_at", None)
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("ADMIN_ID", "999")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "test-aai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("OPENROUTER_MODELS", "m1:free,m2:free,m3:free")


# ─── Unit tests: transcriber helpers ────────────────────────────────


def test_filter_ai_speaker_names_rejects_placeholders_and_out_of_range():
    raw = {
        "1": "Иван",
        "2": "Спикер 2",
        "3": "Speaker 3",
        "4": "unknown",
        "5": "неизвестно",
        "6": "/cmd",
        "7": "x" * 51,
        "8": "Line1\nLine2",
        "9": "OutOfRange",
        "0": "Zero",
        "bad": "NotInt",
    }
    assert filter_ai_speaker_names(raw, speakers_count=8) == {"1": "Иван"}
    assert filter_ai_speaker_names({"1": "Анна"}, speakers_count=1) == {}
    assert filter_ai_speaker_names(["not", "a", "dict"], speakers_count=2) == {}


def test_extract_meaningful_text_strips_speaker_headers_and_metadata():
    diarized_short = "🔵 Спикер 1 [00:00]\nОк"
    assert extract_meaningful_text(diarized_short) == "Ок"
    assert len(extract_meaningful_text(diarized_short)) < 10

    formatted_short = (
        "📝 Расшифровка\n"
        "━━━━━━━━━━━━━━━━━━\n"
        "📁 Файл: voice.ogg\n"
        "⏱ Длительность: 2 сек\n"
        "━━━━━━━━━━━━━━━━━━\n\n"
        "🔵 Спикер 1 [00:00]\nПонял\n"
    )
    assert extract_meaningful_text(formatted_short) == "Понял"
    assert len(extract_meaningful_text(formatted_short)) < 10

    diarized_real = (
        "🔵 Спикер 1 [00:00]\nИван, давай отправим релиз завтра.\n\n"
        "🟢 Спикер 2 [00:05]\nДа, беру на себя."
    )
    assert "Иван, давай отправим релиз завтра." in extract_meaningful_text(diarized_real)
    assert "Спикер 1" not in extract_meaningful_text(diarized_real)


# ─── Unit tests: formatter OpenRouter detection & extraction ────────


async def test_detect_speaker_names_empty_dict_stops_immediately_and_filters_placeholders(
    monkeypatch,
):
    called_models = []

    def fake_post(self, url, headers=None, json=None):
        called_models.append(json["model"])
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"message": {"content": "{}"}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    result = await formatter.detect_speaker_names(
        "🔵 Спикер 1 [00:00]\nОбсуждаем квартальный план и сроки.",
        speakers_count=2,
        mode="paid",
        models=["openai/gpt-4o-mini", "anthropic/claude-3-haiku"],
    )
    assert result == {}
    # Valid empty {} must terminate immediately without trying the second model
    assert called_models == ["openai/gpt-4o-mini"]


async def test_detect_speaker_names_free_mode_offset_fences_and_fallback(monkeypatch):
    called_models = []

    def fake_post(self, url, headers=None, json=None):
        called_models.append(json["model"])
        if json["model"] == "m2:free":
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {"choices": [{"message": {"content": "not valid json"}}]},
            )
        content = '```json\n{"detected_speakers": {"1": "Иван", "2": "Speaker 2"}}\n```'
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"message": {"content": content}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    result = await formatter.detect_speaker_names(
        "🔵 Спикер 1 [00:00]\nПривет, я Иван, давай начнём встречу.",
        speakers_count=2,
        mode="free",
        models=["m1:free", "m2:free", "m3:free"],
    )
    # In free mode with >=2 models, starts at index 1 to avoid colliding with format_with_llm on m1:free
    assert called_models == ["m2:free", "m3:free"]
    assert result == {"1": "Иван"}


async def test_extract_meeting_action_items_strict_schema_fallback_and_prompt_contract(
    monkeypatch,
):
    sent_payloads = []
    responses = [
        # 1) Malformed JSON -> advance
        "{broken json",
        # 2) Wrapped object missing top-level section keys -> advance (must NOT return false empty!)
        json.dumps({"result": {"decisions": ["Переносим релиз"]}}),
        # 3) Wrong field type (string instead of list) -> advance
        json.dumps({"key_moments": "not a list", "decisions": []}),
        # 4) Wrong detected_speakers type (list instead of dict) -> advance
        json.dumps({"key_moments": ["Ok"], "detected_speakers": ["Иван"]}),
        # 5) Valid schema with placeholder filtered out and localized empty deadline cleaned
        json.dumps(
            {
                "detected_speakers": {"1": "Пётр", "2": "Спикер 2"},
                "key_moments": ["Обсудили релиз 2.0"],
                "decisions": ["Выкатываем в пятницу"],
                "action_items": [
                    {"task": "Собрать билд", "assignee": "Спикер 1", "deadline": "пятница"},
                    {"task": "Проверить логи", "assignee": "не указан", "deadline": "не указано"},
                ],
            },
            ensure_ascii=False,
        ),
    ]

    def fake_post(self, url, headers=None, json=None):
        sent_payloads.append(json)
        content = responses.pop(0)
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"message": {"content": content}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    long_transcript = (
        "🔵 Спикер 1 [00:00]\n" + ("Долгое обсуждение релиза и сроков. " * 25) + "\n\n"
        "🟢 Спикер 2 [01:00]\nПётр, соберёшь билд к пятнице?"
    )
    res = await formatter.extract_meeting_action_items(
        long_transcript,
        language="ru",
        speakers_count=2,
        saved_speaker_names={"1": "Иван"},
        saved_speaker_sources={"1": "manual"},
        mode="paid",
        models=["m1", "m2", "m3", "m4", "m5"],
    )

    assert res.error == ""
    assert res.model_used == "m5"
    assert len(sent_payloads) == 5
    # Canonical speaker labels + nonce-tagged <transcript_...> before <saved_speaker_names_...>
    prompt_text = sent_payloads[0]["messages"][0]["content"]
    assert "🔵 Спикер 1 [00:00]" in prompt_text
    assert "Спикер 1 / Speaker 1: Иван [manual]" in prompt_text
    assert prompt_text.index("<transcript_") < prompt_text.index("<saved_speaker_names_")
    assert res.key_moments == ["Обсудили релиз 2.0"]
    assert res.decisions == ["Выкатываем в пятницу"]
    assert res.action_items == [
        {"task": "Собрать билд", "assignee": "Спикер 1", "deadline": "пятница"},
        {"task": "Проверить логи", "assignee": None, "deadline": None},
    ]
    assert res.detected_speakers == {"1": "Пётр"}

    rendered = formatter.render_action_items(
        res,
        language="ru",
        effective_speaker_names={"1": "Иван"},
        mismatch_notices=[("1", "Пётр", "Иван")],
    )
    assert "🔑 Ключевые моменты" in rendered
    assert "✅ Принятые решения" in rendered
    assert "📌 Задачи" in rendered
    assert "Ответственный: Иван; Срок: пятница" in rendered
    assert "Проверить логи" in rendered
    assert "не указан" not in rendered
    assert "⚠️ ИИ распознал другие имена: Спикер 1 — Пётр (введено вручную: Иван)" in rendered


async def test_detect_and_extract_budgets_exhaustion_and_en_empty_rendering(monkeypatch):
    # 1. detect_speaker_names respects max_models=2 on HTTP 500s
    called = []

    def fail_post(self, url, headers=None, json=None):
        called.append(json["model"])
        return SimpleNamespace(status_code=500, text="server error", json=lambda: {})

    monkeypatch.setattr(httpx.Client, "post", fail_post)
    assert (
        await formatter.detect_speaker_names(
            "🔵 Спикер 1 [00:00]\nДостаточно длинный текст для проверки лимита моделей.",
            speakers_count=2,
            mode="paid",
            models=["m1", "m2", "m3"],
            max_models=2,
        )
        == {}
    )
    assert called == ["m1", "m2"]

    # 2. detect_speaker_names returns {} promptly on total_timeout
    import time

    def slow_post(self, url, headers=None, json=None):
        time.sleep(0.3)
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"message": {"content": '{"1": "Late"}'}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", slow_post)
    assert (
        await formatter.detect_speaker_names(
            "🔵 Спикер 1 [00:00]\nДостаточно длинный текст для проверки общего таймаута.",
            speakers_count=2,
            models=["m1"],
            total_timeout=0.05,
        )
        == {}
    )

    # 3. extract_meeting_action_items returns error (no raw JSON leak) when all models fail or timeout
    monkeypatch.setattr(httpx.Client, "post", fail_post)
    failed = await formatter.extract_meeting_action_items(
        "🔵 Speaker 1 [00:00]\nLong enough English discussion text.",
        language="en",
        speakers_count=1,
        models=["m1", "m2"],
    )
    assert failed.error
    assert failed.model_used == "none"

    monkeypatch.setattr(formatter, "LLM_TOTAL_TIMEOUT", 0.05)
    monkeypatch.setattr(httpx.Client, "post", slow_post)
    timed_out = await formatter.extract_meeting_action_items(
        "🔵 Speaker 1 [00:00]\nLong enough English discussion text.",
        language="en",
        speakers_count=1,
        models=["m1"],
    )
    assert "время ожидания" in timed_out.error

    # 4. render_action_items omits empty sections, appends EN empty_note, and supports string action_items
    empty_res = ActionItemsResult(key_moments=["Discussed weather"], decisions=[], action_items=[])
    rendered_empty = formatter.render_action_items(empty_res, language="en")
    assert "🔑 Key Moments" in rendered_empty
    assert "✅ Decisions" not in rendered_empty
    assert "📌 Action Items" not in rendered_empty
    assert "No explicit decisions or action items" in rendered_empty

    km, dec, items, det = formatter._parse_action_items_payload(
        json.dumps({"key_moments": [], "action_items": ["Send report to Alice"], "decisions": []}),
        speakers_count=1,
    )
    assert km == [] and dec == [] and det == {}
    assert items == [{"task": "Send report to Alice", "assignee": None, "deadline": None}]
    rendered_en = formatter.render_action_items(
        ActionItemsResult(action_items=items), language="en"
    )
    assert "📋 Meeting Outcomes & Action Items" in rendered_en
    assert "• Send report to Alice" in rendered_en


async def test_json_mode_retry_extract_object_strict_schema_bullets_list_assignee_and_excerpt(
    monkeypatch,
):
    # 1. response_format={"type": "json_object"} sent first; HTTP 400 retries once without it
    seen_payloads = []

    def fake_post(self, url, headers=None, json=None):
        seen_payloads.append(dict(json))
        if len(seen_payloads) == 1:
            return SimpleNamespace(status_code=400, text="response_format unsupported", json=lambda: {})
        content = (
            "<think>Checking names and tasks</think>\n"
            "Here is the JSON result:\n"
            + json_module.dumps(
                {
                    "detected_speakers": {"1": "Иван"},
                    "key_moments": ["• Обсудили план {Q4}", "- Утвердили бюджет"],
                    "decisions": ["* Переходим на новый сервер"],
                    "action_items": [
                        {
                            "task": "• Подготовить релиз",
                            "assignee": ["Иван", "Мария", "не указан"],
                            "deadline": "пятница",
                        }
                    ],
                },
                ensure_ascii=False,
            )
            + "\nHope this helps!"
        )
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"finish_reason": "stop", "message": {"content": content}}]},
        )

    json_module = json
    monkeypatch.setattr(httpx.Client, "post", fake_post)
    res = await formatter.extract_meeting_action_items(
        "🔵 Спикер 1 [00:00]\nПривет, я Иван. Готовим релиз вместе с Марией.",
        language="ru",
        speakers_count=2,
        models=["m1:free"],
    )
    assert res.error == ""
    assert res.model_used == "m1:free"
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in seen_payloads[1]
    assert res.key_moments == ["Обсудили план {Q4}", "Утвердили бюджет"]
    assert res.decisions == ["Переходим на новый сервер"]
    assert res.action_items == [
        {"task": "Подготовить релиз", "assignee": "Иван, Мария", "deadline": "пятница"}
    ]
    assert res.detected_speakers == {"1": "Иван"}

    # 2. Strict schema rejects partial hallucinated keys and non-string section entries
    with pytest.raises(ValueError, match="missing required top-level section keys"):
        formatter._parse_action_items_payload(
            json.dumps({"key_moments": ["Only one key"], "tasks": ["Wrong key name"]}),
            speakers_count=2,
        )
    with pytest.raises(ValueError, match="entries must be strings"):
        formatter._parse_action_items_payload(
            json.dumps({"key_moments": [{"nested": "bad"}], "decisions": [], "action_items": []}),
            speakers_count=2,
        )
    with pytest.raises(ValueError, match="entries must be objects or strings"):
        formatter._parse_action_items_payload(
            json.dumps({"key_moments": [], "decisions": [], "action_items": [123]}),
            speakers_count=2,
        )

    # 3. detect_speaker_names bounds huge transcripts to SPEAKER_DETECT_MAX_CHARS preserving start & end
    #    and sends response_format={"type": "json_object"} on its initial call.
    captured_payloads = []

    def capture_detect(self, url, headers=None, json=None):
        captured_payloads.append(dict(json))
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"finish_reason": "stop", "message": {"content": '{"detected_speakers": {"1": "Анна"}}'}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", capture_detect)
    huge_transcript = (
        "🔵 Спикер 1 [00:00]\nПривет, я Анна. "
        + ("Длинное обсуждение деталей проекта. " * 600)
        + "\n\n🟢 Спикер 2 [59:00]\nСпасибо, Анна, до связи!"
    )
    assert len(huge_transcript) > formatter.SPEAKER_DETECT_MAX_CHARS
    detected = await formatter.detect_speaker_names(
        huge_transcript, speakers_count=2, models=["m1:free"]
    )
    assert detected == {"1": "Анна"}
    assert captured_payloads[0].get("response_format") == {"type": "json_object"}
    prompt0 = captured_payloads[0]["messages"][0]["content"]
    assert "[...]" in prompt0
    assert "Привет, я Анна." in prompt0
    assert "до связи!" in prompt0
    assert len(prompt0) < formatter.SPEAKER_DETECT_MAX_CHARS + 2000

    # 4. HTTP 422 retry strips response_format; if retry also fails, cleanly advances to m2:free
    retry_calls = []

    def fake_422_then_fallback(self, url, headers=None, json=None):
        retry_calls.append((json["model"], "response_format" in json))
        if json["model"] == "m1:free":
            return SimpleNamespace(status_code=422, text="unprocessable", json=lambda: {})
        if json["model"] == "m2:free" and "response_format" in json:
            return SimpleNamespace(status_code=422, text="unsupported response_format", json=lambda: {})
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json_module.dumps(
                                {
                                    "detected_speakers": {},
                                    "key_moments": ["Созвон завершён"],
                                    "decisions": [],
                                    "action_items": [],
                                },
                                ensure_ascii=False,
                            )
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_422_then_fallback)
    res_422 = await formatter.extract_meeting_action_items(
        "[00:00] Короткий созвон без спикеров.",
        language="ru",
        speakers_count=0,
        models=["m1:free", "m2:free"],
    )
    assert res_422.error == ""
    assert res_422.model_used == "m2:free"
    assert retry_calls == [
        ("m1:free", True),
        ("m1:free", False),
        ("m2:free", True),
        ("m2:free", False),
    ]

    # 5. _extract_json_object handles unbalanced braces/escaped quotes inside JSON strings,
    #    non-JSON {prose} before/after, prose-wrapped fences, and pathological inputs in O(N) time.
    tricky_json = json.dumps(
        {"detected_speakers": {"1": 'Аня "lead" } {'}, "key_moments": [], "decisions": [], "action_items": []},
        ensure_ascii=False,
    )
    wrapped_prose = f'Note {{not json}} before "quote" {tricky_json} and {{trailing note}}'
    assert json.loads(formatter._extract_json_object(wrapped_prose))["detected_speakers"] == {"1": 'Аня "lead" } {'}

    fenced_with_prose = f"Sure! Here is the output:\n```json\n{tricky_json}\n```\nDone."
    assert json.loads(formatter._extract_json_object(fenced_with_prose))["detected_speakers"] == {"1": 'Аня "lead" } {'}

    # Unclosed leading brace in prose before valid JSON object
    unclosed_prefix = f"Prefix {{unclosed {tricky_json}"
    assert json.loads(formatter._extract_json_object(unclosed_prefix))["detected_speakers"] == {"1": 'Аня "lead" } {'}

    # Pathological ReDoS / quadratic inputs must return quickly without hanging
    assert formatter._extract_json_object("```" + (" " * 5000) + "X").startswith("```")
    assert formatter._find_balanced_json_objects("{" * 5000) == []

    # 6. Action-items prompt for un-diarized YouTube (speakers_count=0) omits saved_speaker_names & false count
    yt_prompts = []
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, headers=None, json=None: (
            yt_prompts.append(json["messages"][0]["content"]),
            SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": '{"detected_speakers": {}, "key_moments": ["Point"], "decisions": [], "action_items": []}'
                            },
                        }
                    ]
                },
            ),
        )[1],
    )
    await formatter.extract_meeting_action_items(
        "[00:00] YouTube interview subtitle text.",
        language="en",
        speakers_count=0,
        models=["m1:free"],
    )
    assert "<saved_speaker_names_" not in yt_prompts[0]
    assert "Speakers count: 1" not in yt_prompts[0]
    assert 'Always set "detected_speakers" to {}' in yt_prompts[0]


# ─── Integration tests: _process_media pre-publish auto-detection ───


async def test_process_media_auto_detects_names_saves_ai_source_and_publishes_named(
    test_db, monkeypatch, tmp_path
):
    monkeypatch.setattr(media, "TEMP_DIR", tmp_path)
    input_file = tmp_path / "call.ogg"
    input_file.write_bytes(b"ogg")
    wav_file = tmp_path / "call.wav"
    wav_file.write_bytes(b"wav")

    monkeypatch.setattr(media, "get_audio_duration", AsyncMock(return_value=90.0))
    monkeypatch.setattr(media, "extract_audio", AsyncMock(return_value=str(wav_file)))
    monkeypatch.setattr(
        media,
        "transcribe_audio",
        AsyncMock(
            return_value=TranscriptionResult(
                text="Привет, Пётр! Привет, Мария!",
                utterances=[
                    Utterance(speaker="A", text="Привет, Мария! Как дела по проекту?", start_ms=0, end_ms=2000),
                    Utterance(speaker="B", text="Привет, Пётр! Всё готово к релизу.", start_ms=3000, end_ms=5000),
                ],
                language="ru",
                speakers_count=2,
            )
        ),
    )
    long_formatted_body = (
        "🔵 Спикер 1 [00:00]\n" + ("Привет, Мария! Как дела по проекту? " * 130) + "\n\n"
        "🟢 Спикер 2 [00:03]\nПривет, Пётр! Всё готово к релизу."
    )
    get_models_mock = AsyncMock(return_value=["openai/gpt-4o-mini"])
    format_mock = AsyncMock(
        return_value=FormattedResult(
            formatted_text=long_formatted_body,
            model_used="openai/gpt-4o-mini",
        )
    )
    detect_mock = AsyncMock(return_value={"1": "Пётр <Lead>", "2": "Мария"})
    monkeypatch.setattr(media, "_get_models", get_models_mock)
    monkeypatch.setattr(media, "format_with_llm", format_mock)
    monkeypatch.setattr(media, "detect_speaker_names", detect_mock)
    monkeypatch.setattr(
        "bot.services.formatter.get_openrouter_balance",
        AsyncMock(return_value={"remaining": 10.0}),
    )

    bot = _make_bot()
    msg = _make_message(user_id=100, bot=bot)
    await media._process_media(
        msg, str(input_file), "call_<Q4>.ogg", "voice", 100, 0.1, config=_make_config()
    )

    # _get_models resolved once and forwarded to both parallel LLM calls
    assert get_models_mock.await_count == 1
    assert format_mock.await_args.kwargs["models"] == ["openai/gpt-4o-mini"]
    assert detect_mock.await_args.kwargs["models"] == ["openai/gpt-4o-mini"]

    saved = await test_db.get_transcription(1)
    assert saved["file_name"] == "call_<Q4>.ogg"
    # Canonical formatted_text stays with Спикер N
    assert "🔵 Спикер 1 [00:00]" in saved["formatted_text"]
    assert "Пётр <Lead>" not in saved["formatted_text"]
    assert saved["speaker_names"] == {"1": "Пётр <Lead>", "2": "Мария"}
    assert saved["speaker_names_sources"] == {"1": "ai", "2": "ai"}

    # Status messages HTML-escape file_name under ParseMode.HTML
    assert any("call_&lt;Q4&gt;.ogg" in m.text for m in bot.sent_messages)
    assert not any("call_<Q4>.ogg" in m.text for m in bot.sent_messages)

    # Published Telegram chunks have escaped detected names & '🏷 Изменить имена' + '📋 Решения и задачи'
    final_msg = bot.sent_messages[-1]
    combined = "\n".join(m.text for m in bot.sent_messages)
    assert "🔵 Пётр &lt;Lead&gt; [00:00]" in combined
    assert "🟢 Мария [00:03]" in combined
    assert _button_callbacks(final_msg.reply_markup) == [
        ("🏷 Изменить имена", "rename_start:1"),
        ("📋 Решения и задачи", "action_items:1"),
    ]

    # .txt export (>4000) contains raw detected names and temp file is cleaned up
    assert len(bot.sent_docs) == 1
    assert "🔵 Пётр <Lead> [00:00]" in bot.sent_docs[0]["content"]
    assert "&lt;" not in bot.sent_docs[0]["content"]
    assert not Path(bot.sent_docs[0]["path"]).exists()


async def test_process_media_degrades_silently_when_detection_times_out(
    test_db, monkeypatch, tmp_path
):
    input_file = tmp_path / "call.ogg"
    input_file.write_bytes(b"ogg")
    wav_file = tmp_path / "call.wav"
    wav_file.write_bytes(b"wav")

    monkeypatch.setattr(media, "get_audio_duration", AsyncMock(return_value=15.0))
    monkeypatch.setattr(media, "extract_audio", AsyncMock(return_value=str(wav_file)))
    monkeypatch.setattr(
        media,
        "transcribe_audio",
        AsyncMock(
            return_value=TranscriptionResult(
                text="Привет! Как дела по проекту?",
                utterances=[
                    Utterance(speaker="A", text="Привет! Как дела?", start_ms=0, end_ms=1000),
                    Utterance(speaker="B", text="Всё отлично, спасибо!", start_ms=2000, end_ms=3000),
                ],
                language="ru",
                speakers_count=2,
            )
        ),
    )
    monkeypatch.setattr(media, "_get_models", AsyncMock(return_value=["openai/gpt-4o-mini"]))
    monkeypatch.setattr(
        media,
        "format_with_llm",
        AsyncMock(
            return_value=FormattedResult(
                formatted_text="🔵 Спикер 1 [00:00]\nПривет!\n\n🟢 Спикер 2 [00:02]\nВсё отлично!",
                model_used="openai/gpt-4o-mini",
            )
        ),
    )

    cancelled = False

    async def slow_detect(*args, **kwargs):
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
            return {"1": "TooLate"}
        except asyncio.CancelledError:
            cancelled = True
            raise

    # Exercise real wait_for timeout & finally task cancellation with shortened budget
    monkeypatch.setattr(media, "DETECT_POST_FORMAT_TIMEOUT", 0.02)
    monkeypatch.setattr(media, "detect_speaker_names", slow_detect)
    monkeypatch.setattr(
        "bot.services.formatter.get_openrouter_balance",
        AsyncMock(return_value={"remaining": 10.0}),
    )

    bot = _make_bot()
    msg = _make_message(user_id=100, bot=bot)
    await media._process_media(
        msg, str(input_file), "call.ogg", "voice", 100, 0.1, config=_make_config()
    )

    assert cancelled is True
    saved = await test_db.get_transcription(1)
    assert saved["speaker_names"] == {}
    assert "🔵 Спикер 1 [00:00]" in bot.sent_messages[-1].text
    assert _button_callbacks(bot.sent_messages[-1].reply_markup) == [
        ("🏷 Назвать спикеров", "rename_start:1"),
        ("📋 Решения и задачи", "action_items:1"),
    ]


async def test_process_media_single_speaker_russian_skips_detection_and_attaches_action_items(
    test_db, monkeypatch, tmp_path
):
    input_file = tmp_path / "mono.ogg"
    input_file.write_bytes(b"ogg")
    wav_file = tmp_path / "mono.wav"
    wav_file.write_bytes(b"wav")

    monkeypatch.setattr(media, "get_audio_duration", AsyncMock(return_value=15.0))
    monkeypatch.setattr(media, "extract_audio", AsyncMock(return_value=str(wav_file)))
    monkeypatch.setattr(
        media,
        "transcribe_audio",
        AsyncMock(
            return_value=TranscriptionResult(
                text="Надо до пятницы отправить отчёт клиенту.",
                utterances=[
                    Utterance(
                        speaker="A",
                        text="Надо до пятницы отправить отчёт клиенту.",
                        start_ms=0,
                        end_ms=3000,
                    )
                ],
                language="ru",
                speakers_count=1,
            )
        ),
    )
    detect_spy = AsyncMock()
    monkeypatch.setattr(media, "detect_speaker_names", detect_spy)
    monkeypatch.setattr(
        media,
        "format_with_llm",
        AsyncMock(
            return_value=FormattedResult(
                formatted_text="🔵 Спикер 1 [00:00]\nНадо до пятницы отправить отчёт клиенту.",
                model_used="openai/gpt-4o-mini",
            )
        ),
    )
    monkeypatch.setattr(
        "bot.services.formatter.get_openrouter_balance",
        AsyncMock(return_value={"remaining": 10.0}),
    )

    bot = _make_bot()
    msg = _make_message(user_id=100, bot=bot)
    await media._process_media(
        msg, str(input_file), "mono.ogg", "voice", 100, 0.1, config=_make_config()
    )

    assert detect_spy.await_count == 0
    assert _button_callbacks(bot.sent_messages[-1].reply_markup) == [
        ("📋 Решения и задачи", "action_items:1"),
    ]


# ─── Integration tests: FSM AI badge, confirm, and clear button ────


async def test_fsm_ai_badge_confirm_without_resend_and_clear_button(test_db):
    cfg = _make_config()
    bot = _make_bot()
    state = _make_fsm(user_id=100)

    tid = await test_db.add_transcription(100, "call.ogg", "voice", 60.0)
    await test_db.complete_transcription(tid, language="ru", speakers_count=2)
    text = "🔵 Спикер 1 [00:00]\nПривет, Мария!\n\n🟢 Спикер 2 [00:05]\nПривет, Пётр!"
    await test_db.save_raw_text(tid, text)
    await test_db.save_formatted_text(tid, text)
    await test_db.save_speaker_names(
        tid, {"1": "Пётр", "2": "Мария"}, {"1": "ai", "2": "ai"}
    )

    # 1. Start dialog: prompt shows '(сейчас: Пётр — определил ИИ)' and '🗑 Сбросить имя'
    await media.handle_rename_start(
        _make_callback(f"rename_start:{tid}", user_id=100, bot=bot), state, config=cfg
    )
    assert "(сейчас: Пётр — определил ИИ)" in bot.sent_messages[-1].text
    assert _button_callbacks(bot.sent_messages[-1].reply_markup) == [
        ("⏭ Пропустить", f"rename_skip:{tid}:1"),
        ("❌ Отмена", f"rename_cancel:{tid}"),
        ("🗑 Сбросить имя", f"rename_clear:{tid}:1"),
    ]

    # 2. Explicitly type identical AI name 'Пётр' (promotes ai -> manual), skip Speaker 2 (stays ai)
    await media.handle_rename_text_input(
        _make_message(user_id=100, text="Пётр", bot=bot), state, config=cfg
    )
    before_final = len(bot.sent_messages)
    await media.handle_rename_skip(
        _make_callback(f"rename_skip:{tid}:2", user_id=100, bot=bot), state, config=cfg
    )
    # No transcript re-send; confirms names and promotes only speaker 1 to manual
    assert [m.text for m in bot.sent_messages[before_final:]] == ["Имена подтверждены."]
    saved = await test_db.get_transcription(tid)
    assert saved["speaker_names"] == {"1": "Пётр", "2": "Мария"}
    assert saved["speaker_names_sources"] == {"1": "manual", "2": "ai"}

    # 3. Clear both names via '🗑 Сбросить имя' -> transcript re-sent with 'Спикер N' and '🏷 Назвать спикеров'
    await media.handle_rename_start(
        _make_callback(f"rename_start:{tid}", user_id=100, bot=bot), state, config=cfg
    )
    # Speaker 1 is now manual -> no 'определил ИИ' suffix
    assert "(сейчас: Пётр)" in bot.sent_messages[-1].text
    assert "определил ИИ" not in bot.sent_messages[-1].text

    await media.handle_rename_clear(
        _make_callback(f"rename_clear:{tid}:1", user_id=100, bot=bot), state, config=cfg
    )
    assert "(сейчас: Мария — определил ИИ)" in bot.sent_messages[-1].text
    await media.handle_rename_clear(
        _make_callback(f"rename_clear:{tid}:2", user_id=100, bot=bot), state, config=cfg
    )

    saved_after_clear = await test_db.get_transcription(tid)
    assert saved_after_clear["speaker_names"] == {}
    assert saved_after_clear["speaker_names_sources"] == {}
    assert "🔵 Спикер 1 [00:00]" in bot.sent_messages[-1].text
    assert _button_callbacks(bot.sent_messages[-1].reply_markup) == [
        ("🏷 Назвать спикеров", f"rename_start:{tid}"),
        ("📋 Решения и задачи", f"action_items:{tid}"),
    ]


# ─── Integration tests: action_items:{id} callback ──────────────────


async def test_action_items_auth_ownership_double_tap_and_fsm_clear(test_db, monkeypatch):
    cfg = _make_config(admin_id=999)
    tid = await test_db.add_transcription(100, "call.ogg", "voice", 60.0)
    await test_db.complete_transcription(tid, language="ru", speakers_count=2)
    await test_db.save_raw_text(
        tid,
        "🔵 Спикер 1 [00:00]\nДавай согласуем план работ.\n\n"
        "🟢 Спикер 2 [00:05]\nДа, беру задачу на завтра.",
    )

    # Invalid callback ID
    bad_cb = _make_callback("action_items:notanint", user_id=100)
    await media.handle_action_items_callback(bad_cb, None, config=cfg)
    assert bad_cb.answer.await_args.kwargs["show_alert"] is True

    # Unauthorized & non-owner concurrent clicks (same user) are denied and keep active FSM intact
    other_state = _make_fsm(user_id=200, chat_id=200)
    await other_state.set_state(media.SpeakerNamingStates.waiting_for_name)
    await other_state.set_data({"transcription_id": 999, "current_step": 1})

    unauth_cb1 = _make_callback(f"action_items:{tid}", user_id=777)
    unauth_cb2 = _make_callback(f"action_items:{tid}", user_id=777)
    other_cb1 = _make_callback(f"action_items:{tid}", user_id=200, chat_id=200)
    other_cb2 = _make_callback(f"action_items:{tid}", user_id=200, chat_id=200)
    await asyncio.gather(
        media.handle_action_items_callback(unauth_cb1, None, config=cfg),
        media.handle_action_items_callback(unauth_cb2, None, config=cfg),
        media.handle_action_items_callback(other_cb1, other_state, config=cfg),
        media.handle_action_items_callback(other_cb2, other_state, config=cfg),
    )
    for denied in (unauth_cb1, unauth_cb2, other_cb1, other_cb2):
        assert denied.answer.await_args.args[0] == "❌ У вас нет доступа."
    assert await other_state.get_state() == media.SpeakerNamingStates.waiting_for_name.state

    # Active speaker-naming FSM is cleared on click, and deterministic double-tap blocks 2nd LLM run
    bot = _make_bot()
    state = _make_fsm(user_id=100)
    await state.set_state(media.SpeakerNamingStates.waiting_for_name)
    await state.set_data({"transcription_id": tid, "current_step": 1})

    entered = asyncio.Event()
    gate = asyncio.Event()
    calls = 0

    async def slow_extract(*args, **kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        await gate.wait()
        return ActionItemsResult(
            key_moments=["Согласовали план"],
            decisions=["Берём в работу"],
            action_items=[{"task": "Сделать задачу", "assignee": "Иван", "deadline": "завтра"}],
            model_used="openai/gpt-4o-mini",
        )

    monkeypatch.setattr(media, "extract_meeting_action_items", slow_extract)

    cb1 = _make_callback(f"action_items:{tid}", user_id=100, bot=bot)
    cb2 = _make_callback(f"action_items:{tid}", user_id=100, bot=bot)
    t1 = asyncio.create_task(media.handle_action_items_callback(cb1, state, config=cfg))
    await entered.wait()
    await media.handle_action_items_callback(cb2, state, config=cfg)
    gate.set()
    await t1

    assert calls == 1
    assert await state.get_state() is None
    assert cb2.answer.await_args.args[0] == "⏳ Уже анализирую эту запись..."
    assert "📌 Задачи" in bot.sent_messages[-1].text

    # Subsequent click by the same user after completion triggers a fresh LLM call (no DB cache)
    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid}", user_id=100, bot=bot), state, config=cfg
    )
    assert calls == 2

    # ADMIN_ID can access another user's transcription
    admin_bot = _make_bot()
    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid}", user_id=999, chat_id=999, bot=admin_bot),
        None,
        config=cfg,
    )
    assert calls == 3
    assert "📌 Задачи" in admin_bot.sent_messages[-1].text


async def test_action_items_expired_short_missing_key_and_llm_error_never_resends_raw(
    test_db, monkeypatch
):
    cfg = _make_config()
    bot = _make_bot()

    # 1. Expired (>180d) -> no status flicker
    tid_expired = await test_db.add_transcription(100, "old.ogg", "voice", 30.0)
    await test_db.complete_transcription(tid_expired, language="ru", speakers_count=1)
    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid_expired}", user_id=100, bot=bot), None, config=cfg
    )
    assert len(bot.sent_messages) == 1
    assert "180 дней" in bot.sent_messages[-1].text

    # 2. Short diarized text (<10 meaningful chars despite '🔵 Спикер 1 [00:00]\n') -> no LLM call
    extract_spy = AsyncMock()
    monkeypatch.setattr(media, "extract_meeting_action_items", extract_spy)
    tid_short = await test_db.add_transcription(100, "ok.ogg", "voice", 2.0)
    await test_db.complete_transcription(tid_short, language="en", speakers_count=1)
    await test_db.save_raw_text(tid_short, "🔵 Speaker 1 [00:00]\nOkay")
    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid_short}", user_id=100, bot=bot), None, config=cfg
    )
    assert extract_spy.await_count == 0
    assert "No explicit decisions or action items" in bot.sent_messages[-1].text

    # 3. Missing OPENROUTER_API_KEY -> error only, no raw transcript
    tid_real = await test_db.add_transcription(100, "real.ogg", "voice", 30.0)
    await test_db.complete_transcription(tid_real, language="ru", speakers_count=1)
    raw_secret = "🔵 Спикер 1 [00:00]\nУникальный сырой текст который не должен дублироваться."
    await test_db.save_raw_text(tid_real, raw_secret)
    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid_real}", user_id=100, bot=bot),
        None,
        config=_make_config(openrouter_key=""),
    )
    assert "API-ключ OpenRouter" in bot.sent_messages[-1].text
    assert "Уникальный сырой текст" not in bot.sent_messages[-1].text

    # 4. OpenRouter error -> edits status with error, does NOT resend raw transcript
    monkeypatch.setattr(
        media,
        "extract_meeting_action_items",
        AsyncMock(return_value=ActionItemsResult(error="Timeout <90s>")),
    )
    before = len(bot.sent_messages)
    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid_real}", user_id=100, bot=bot), None, config=cfg
    )
    status_msg = bot.sent_messages[before]
    status_msg.edit_text.assert_awaited_once()
    edited = status_msg.edit_text.await_args.args[0]
    assert "Timeout &lt;90s&gt;" in edited
    assert "Уникальный сырой текст" not in edited


async def test_action_items_concurrent_manual_rename_race_inaccessible_msg_and_txt_export(
    test_db, monkeypatch, tmp_path
):
    monkeypatch.setattr(media, "TEMP_DIR", tmp_path)
    cfg = _make_config()
    bot = _make_bot()

    tid = await test_db.add_transcription(100, "long_call.mp3", "audio", 1200.0)
    await test_db.complete_transcription(tid, language="ru", speakers_count=2)
    await test_db.save_raw_text(
        tid,
        "🔵 Спикер 1 [00:00]\nПривет, Мария! Давай обсудим все задачи.\n\n"
        "🟢 Спикер 2 [00:05]\nПривет, Пётр! Беру на себя документацию.",
    )

    # Simulate user manually saving Speaker 1 = 'Иван <PM>' WHILE OpenRouter call is in flight
    async def extract_with_concurrent_manual_save(*args, **kwargs):
        await test_db.save_speaker_names(tid, {"1": "Иван <PM>"}, {"1": "manual"})
        return ActionItemsResult(
            key_moments=["Пункт с тегом <tag> & " + ("подробности " * 360)],
            decisions=["Фиксируем релиз"],
            action_items=[{"task": "Написать доки", "assignee": "Спикер 2", "deadline": None}],
            detected_speakers={"1": "Пётр", "2": "Мария"},
            model_used="openai/gpt-4o-mini",
        )

    monkeypatch.setattr(media, "extract_meeting_action_items", extract_with_concurrent_manual_save)

    # Trigger from an InaccessibleMessage (>48h old)
    old_msg = InaccessibleMessage(
        chat=Chat(id=100, type="private"),
        message_id=77,
        date=0,
    )
    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid}", user_id=100, bot=bot, message=old_msg),
        None,
        config=cfg,
    )

    # Manual Speaker 1 was NOT overwritten; missing Speaker 2 was backfilled as 'ai'
    final_record = await test_db.get_transcription(tid)
    assert final_record["speaker_names"] == {"1": "Иван <PM>", "2": "Мария"}
    assert final_record["speaker_names_sources"] == {"1": "manual", "2": "ai"}

    result_chunks = bot.sent_messages[1:]
    assert len(result_chunks) >= 2
    assert all(len(m.text) <= 4096 for m in result_chunks)

    combined_tg = "\n".join(m.text for m in result_chunks)
    assert "&lt;tag&gt; &amp;" in combined_tg
    assert "Ответственный: Мария" in combined_tg
    assert "💡 Сохранены распознанные имена: Спикер 2 — Мария" in combined_tg
    assert "⚠️ ИИ распознал другие имена: Спикер 1 — Пётр (введено вручную: Иван &lt;PM&gt;)" in combined_tg

    # Long output (>4000 chars) attached as raw .txt with temp file removed
    assert len(bot.sent_docs) == 1
    assert bot.sent_docs[0]["filename"] == "long_call.mp3_итоги.txt"
    assert "Иван <PM>" in bot.sent_docs[0]["content"]
    assert "&lt;" not in bot.sent_docs[0]["content"]
    assert not Path(bot.sent_docs[0]["path"]).exists()


async def test_action_items_forwards_prompt_args_ignores_ai_mismatch_and_handles_delete_or_send_errors(
    test_db, monkeypatch
):
    cfg = _make_config()
    await test_db.update_user_llm_mode(100, "free")

    tid = await test_db.add_transcription(100, "sync.ogg", "voice", 120.0)
    await test_db.complete_transcription(tid, language="ru", speakers_count=2)
    raw_text = (
        "🔵 Спикер 1 [00:00]\nОбсуждаем квартальные цели команды.\n\n"
        "🟢 Спикер 2 [00:05]\nБеру подготовку презентации на понедельник."
    )
    await test_db.save_raw_text(tid, raw_text)
    await test_db.save_speaker_names(
        tid, {"1": "Иван", "2": "Мария"}, {"1": "manual", "2": "ai"}
    )

    captured = {}

    async def spy_extract(text, **kwargs):
        captured["text"] = text
        captured.update(kwargs)
        # AI returns a different name for Speaker 2 whose source is 'ai' (must NOT overwrite or warn 'введено вручную')
        return ActionItemsResult(
            key_moments=["Обсудили квартальные цели"],
            decisions=["Готовим презентацию"],
            action_items=[{"task": "Подготовить презентацию", "assignee": "Мария", "deadline": "понедельник"}],
            detected_speakers={"2": "Анна"},
            model_used="m1:free",
        )

    monkeypatch.setattr(media, "extract_meeting_action_items", spy_extract)

    # 1. Verify forwarded args, AI-source non-mismatch, and resilience to status_msg.delete() failure
    bot = _make_bot()
    orig_send = bot.send_message.side_effect

    async def send_with_broken_delete(chat_id, text, reply_markup=None, **kwargs):
        msg = await orig_send(chat_id, text, reply_markup=reply_markup, **kwargs)
        if "Анализирую запись" in text:
            msg.delete = AsyncMock(side_effect=RuntimeError("message to delete not found"))
        return msg

    bot.send_message = AsyncMock(side_effect=send_with_broken_delete)

    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid}", user_id=100, bot=bot), None, config=cfg
    )

    # Canonical 'Спикер 1' (NOT substituted 'Иван'), both saved dicts, and user's 'free' mode forwarded
    assert captured["text"] == raw_text
    assert captured["saved_speaker_names"] == {"1": "Иван", "2": "Мария"}
    assert captured["saved_speaker_sources"] == {"1": "manual", "2": "ai"}
    assert captured["mode"] == "free"

    # Existing 'ai' speaker is neither overwritten nor reported as a manual mismatch
    record = await test_db.get_transcription(tid)
    assert record["speaker_names"] == {"1": "Иван", "2": "Мария"}
    assert record["speaker_names_sources"] == {"1": "manual", "2": "ai"}
    delivered = bot.sent_messages[-1].text
    assert "📌 Задачи" in delivered
    assert "⚠️ ИИ распознал другие имена" not in delivered
    assert "введено вручную" not in delivered

    # 2. Failure during chunk send AFTER status_msg.delete() falls back to send_message and releases lock
    bot2 = _make_bot()
    orig_send2 = bot2.send_message.side_effect
    send_count = 0

    async def send_fails_on_chunk(chat_id, text, reply_markup=None, **kwargs):
        nonlocal send_count
        send_count += 1
        if send_count == 2:
            raise RuntimeError("Telegram network glitch")
        return await orig_send2(chat_id, text, reply_markup=reply_markup, **kwargs)

    bot2.send_message = AsyncMock(side_effect=send_fails_on_chunk)

    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid}", user_id=100, bot=bot2), None, config=cfg
    )
    status_msg = bot2.sent_messages[0]
    status_msg.delete.assert_awaited_once()
    status_msg.edit_text.assert_not_awaited()
    assert "Не удалось выделить решения и задачи" in bot2.sent_messages[-1].text
    assert (100, tid) not in media._active_action_items_requests
