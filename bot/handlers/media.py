"""Media file handlers — voice messages, video notes, and uploaded files."""

import asyncio
import contextlib
import html
import logging
import time
import uuid
from pathlib import Path

from aiogram import Router, F, Bot
from aiogram.exceptions import TelegramRetryAfter
from aiogram.filters import StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from aiogram.utils.keyboard import InlineKeyboardBuilder

from bot.services.auth import is_user_authorized, is_user_id_authorized
from bot.services.audio import (
    extract_audio,
    get_audio_duration,
    get_wav_duration,
    get_file_type,
    format_duration,
    is_supported_format,
    cleanup_temp_file,
    TEMP_DIR,
    ALL_MEDIA_EXTENSIONS,
)
from bot.config import load_config
from bot.database.db import get_db
from bot.services.formatter import (
    _get_models,
    detect_speaker_names,
    extract_meeting_action_items,
    format_openrouter_balance,
    format_with_llm,
    get_action_items_empty_note,
    render_action_items,
    translate_youtube_text,
)
from bot.services.youtube import sanitize_filename
from bot.services.transcriber import (
    LOCALIZATIONS,
    apply_speaker_names,
    extract_meaningful_text,
    extract_speaker_snippet,
    format_transcription,
    speaker_color_for_number,
    split_message,
    transcribe_audio,
    validate_speaker_name,
)

logger = logging.getLogger(__name__)

router = Router(name="media")

# In-memory concurrency guards preventing duplicate LLM runs per (user_id, transcription_id)
_active_action_items_requests: set[tuple[int, int]] = set()
_active_translate_requests: set[tuple[int, int]] = set()

# Pacing threshold/delay for multi-chunk Telegram replies to avoid HTTP 429 flood limits
CHUNK_PACE_THRESHOLD = 3
CHUNK_PACE_DELAY_SECONDS = 0.35


async def send_chunked_messages(
    send_fn,
    parts: list[str],
    *,
    final_reply_markup=None,
    pause_seconds: float = CHUNK_PACE_DELAY_SECONDS,
    max_retries: int = 3,
) -> None:
    """Send multi-chunk Telegram messages with flood-limit pacing and TelegramRetryAfter retries."""
    should_pace = len(parts) > CHUNK_PACE_THRESHOLD and pause_seconds > 0
    for i, part in enumerate(parts):
        reply_markup = final_reply_markup if i == len(parts) - 1 else None
        for attempt in range(max_retries):
            try:
                if reply_markup is not None:
                    await send_fn(part, reply_markup=reply_markup)
                else:
                    await send_fn(part)
                break
            except TelegramRetryAfter as e:
                if attempt == max_retries - 1:
                    raise
                retry_delay = max(0.1, float(getattr(e, "retry_after", 1.0)))
                logger.warning(
                    "Telegram 429 on chunk %d/%d; sleeping %.1fs before retry",
                    i + 1,
                    len(parts),
                    retry_delay,
                )
                await asyncio.sleep(retry_delay)
        if should_pace and i < len(parts) - 1:
            await asyncio.sleep(pause_seconds)

# Maximum extra seconds to wait for pre-publish speaker-name detection after format_with_llm finishes
DETECT_POST_FORMAT_TIMEOUT = 5.0


class SpeakerNamingStates(StatesGroup):
    """FSM states for step-by-step post-transcription speaker naming."""

    waiting_for_name = State()


async def clear_active_naming_state(
    bot: Bot | None, state: FSMContext | None
) -> bool:
    """Clear active speaker-naming FSM state atomically before removing prompt keyboard."""
    if state is None:
        return False

    if await state.get_state() is None:
        return False

    data = await state.get_data()
    prompt_chat_id = data.get("prompt_chat_id")
    prompt_message_id = data.get("prompt_message_id")
    # Clear FSM state BEFORE any Telegram network await to prevent double-tap races
    await state.clear()

    if bot is not None and prompt_chat_id is not None and prompt_message_id is not None:
        try:
            await bot.edit_message_reply_markup(
                chat_id=prompt_chat_id,
                message_id=prompt_message_id,
                reply_markup=None,
            )
        except Exception:
            pass

    return True


def build_transcription_keyboard(
    transcription_id: int,
    language: str | None,
    speakers_count: int,
    *,
    has_custom_names: bool = False,
    include_translate: bool = True,
) -> InlineKeyboardMarkup:
    """Build inline keyboard for the final chunk of a transcription."""
    builder = InlineKeyboardBuilder()

    if speakers_count >= 2:
        label = "🏷 Изменить имена" if has_custom_names else "🏷 Назвать спикеров"
        builder.row(
            InlineKeyboardButton(
                text=label,
                callback_data=f"rename_start:{transcription_id}",
            )
        )

    builder.row(
        InlineKeyboardButton(
            text="📋 Решения и задачи",
            callback_data=f"action_items:{transcription_id}",
        )
    )

    if include_translate and language != "ru":
        builder.row(
            InlineKeyboardButton(
                text="🇷🇺 Перевести на русский",
                callback_data=f"translate_{transcription_id}",
            )
        )

    return builder.as_markup()

class FileTooLargeError(RuntimeError):
    """Raised when a Telegram file exceeds the configured max_file_size cap."""


async def _download_telegram_file(
    bot: Bot,
    file_id: str,
    suffix: str = ".ogg",
    *,
    max_file_size: int | None = None,
) -> tuple[str, float]:
    """Download a file from Telegram to a unique temp path, cleaning up on any failure."""
    logger.info("Getting file info for file_id %s", file_id)
    file_info = await bot.get_file(file_id, request_timeout=30)
    reported_size = getattr(file_info, "file_size", None) or 0
    if max_file_size is not None and reported_size > max_file_size:
        raise FileTooLargeError(
            f"Reported file size exceeds limit ({reported_size} > {max_file_size} bytes)"
        )

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    file_path = str(TEMP_DIR / f"dl_{uuid.uuid4().hex}{suffix}")

    t0 = time.monotonic()
    try:
        await bot.download(file=file_info, destination=file_path)
        actual = Path(file_path).stat().st_size
        if actual == 0:
            raise RuntimeError(f"Downloaded file is empty: {file_path}")
        if max_file_size is not None and actual > max_file_size:
            raise FileTooLargeError(
                f"Downloaded file exceeds limit ({actual} > {max_file_size} bytes)"
            )

        elapsed = time.monotonic() - t0
        logger.info("Download complete: %s (%d bytes, %.1fs)", file_path, actual, elapsed)
    except FileTooLargeError:
        cleanup_temp_file(file_path)
        raise
    except BaseException as e:
        cleanup_temp_file(file_path)
        from bot.main import redact_bot_tokens
        logger.error("Download failed for file_id=%s: %s", file_id, redact_bot_tokens(str(e)))
        raise

    return file_path, elapsed


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable form."""
    if size_bytes < 1024:
        return f"{size_bytes} Б"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} КБ"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} МБ"


async def _process_media(message: Message, input_path: str, file_name: str, file_type: str, file_size_bytes: int = 0, download_time: float = 0, **kwargs) -> None:
    """Common processing pipeline for all media types.

    Downloads → extracts audio → saves metadata → sends status updates.
    """
    if message.from_user is None:
        return

    config = kwargs.get("config") or load_config()
    db = get_db()
    wav_path = None
    transcription_id: int | None = None
    stt_completed = False

    try:
        # Status: Checking container duration (pre-check before FFmpeg)
        duration = await get_audio_duration(input_path)
        duration_str = format_duration(duration) if duration > 0 else "неизвестно"

        # Early duration limit rejection when container metadata is present
        if duration > config.app.max_audio_duration:
            max_dur = format_duration(config.app.max_audio_duration)
            await message.answer(
                f"❌ Файл слишком длинный ({duration_str}).\n"
                f"Максимальная длительность: {max_dur}"
            )
            return

        # Fast balance pre-check when container duration is known
        if duration > 0:
            pre_balance = await db.get_balance(
                initial_balance=config.app.assemblyai_initial_balance,
                rate_per_hour=config.app.assemblyai_rate_per_hour,
            )
            pre_cost = (duration / 3600) * config.app.assemblyai_rate_per_hour
            if pre_balance["remaining"] < pre_cost:
                await message.answer(
                    f"❌ Недостаточно баланса для обработки.\n"
                    f"💰 Баланс: ${pre_balance['remaining']:.2f}\n"
                    f"💸 Ожидаемая стоимость: ${pre_cost:.2f}\n"
                    f"Пополните баланс на AssemblyAI."
                )
                return

        user = await db.get_user(message.from_user.id)
        llm_mode = user.get("llm_mode", "paid") if user else "paid"

        # Get OpenRouter balance
        or_balance = {"remaining": 0.0, "available": False}
        if config.openrouter.api_key:
            from bot.services.formatter import get_openrouter_balance
            or_balance = await get_openrouter_balance(config.openrouter.api_key)

        # Status: Preparing audio
        safe_file_name = html.escape(file_name, quote=False)
        size_str = format_file_size(file_size_bytes) if file_size_bytes else "неизвестно"
        dl_str = f"{download_time:.1f} сек" if download_time else "—"
        await message.answer(
            f"🔄 Подготавливаю аудио...\n"
            f"📁 {safe_file_name}\n"
            f"💾 Размер: {size_str}\n"
            f"⬇️ Загрузка: {dl_str}\n"
            f"⏱ Длительность: {duration_str}"
        )

        # Extract audio to WAV (bounded to max_audio_duration + 1s to stop decompression bombs)
        wav_path = await extract_audio(
            input_path,
            max_duration_seconds=config.app.max_audio_duration,
        )

        # Verify real duration from PCM WAV size (closes ffprobe == 0 / forged header bypass)
        wav_duration = get_wav_duration(wav_path)
        if wav_duration > duration:
            duration = wav_duration
            duration_str = format_duration(duration)

        if duration > config.app.max_audio_duration:
            max_dur = format_duration(config.app.max_audio_duration)
            await message.answer(
                f"❌ Файл слишком длинный ({duration_str}).\n"
                f"Максимальная длительность: {max_dur}"
            )
            return

        # Atomically check remaining balance (including in-flight jobs) and reserve DB row
        transcription_id, balance = await db.reserve_audio_transcription(
            user_id=message.from_user.id,
            file_name=file_name,
            file_type=file_type,
            duration_seconds=duration,
            initial_balance=config.app.assemblyai_initial_balance,
            rate_per_hour=config.app.assemblyai_rate_per_hour,
        )
        if transcription_id is None:
            est_cost = (duration / 3600) * config.app.assemblyai_rate_per_hour
            await message.answer(
                f"❌ Недостаточно баланса для обработки.\n"
                f"💰 Баланс: ${balance['remaining']:.2f}\n"
                f"💸 Ожидаемая стоимость: ${est_cost:.2f}\n"
                f"Пополните баланс на AssemblyAI."
            )
            return

        # Status: Transcribing (with balance info)
        await message.answer(
            f"🎙 Распознаю речь...\n"
            f"📁 {safe_file_name}\n"
            f"💾 Размер: {size_str}\n"
            f"⬇️ Загрузка: {dl_str}\n"
            f"⏱ Длительность: {duration_str}\n"
            f"💰 Баланс (Звук): ${balance['remaining']:.2f} (~{balance['hours_remaining']:.0f}ч)\n"
            f"📝 ID задачи: {transcription_id}"
        )

        # Heartbeat: periodic updates during long processing
        heartbeat_active = True
        heartbeat_counter = [0]

        async def _heartbeat(stage: str):
            """Send periodic status updates every 30 seconds."""
            while heartbeat_active:
                await asyncio.sleep(30)
                if not heartbeat_active:
                    break
                heartbeat_counter[0] += 1
                elapsed = heartbeat_counter[0] * 30
                try:
                    await message.answer(
                        f"⏳ {stage}... ({elapsed}с)\n"
                        f"📁 {safe_file_name}"
                    )
                except Exception:
                    pass

        # Transcribe via AssemblyAI (with heartbeat)
        heartbeat_task = asyncio.create_task(_heartbeat("Распознаю речь"))
        try:
            result = await transcribe_audio(wav_path)
        finally:
            heartbeat_active = False
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat_task

        # Record AssemblyAI completion and verified audio duration; post-STT errors must NOT revert this
        effective_duration = result.audio_duration if result.audio_duration > 0 else duration
        if effective_duration > 0 and duration <= 0:
            duration = effective_duration
            duration_str = format_duration(duration)
        await db.complete_transcription(
            transcription_id,
            language=result.language,
            speakers_count=result.speakers_count,
            duration_seconds=effective_duration if effective_duration > 0 else None,
        )
        stt_completed = True

        # LLM formatting (if OpenRouter key is configured)
        # Build speaker-labeled text for LLM (with emojis and timestamps)
        from bot.services.transcriber import _speaker_emoji, _format_timestamp, LOCALIZATIONS
        
        if result.utterances:
            speaker_map = {}
            text_parts = []
            
            lang_code = result.language or "en"
            loc = LOCALIZATIONS.get(lang_code, LOCALIZATIONS["en"]) if lang_code in LOCALIZATIONS else LOCALIZATIONS["en"]
            speaker_label = loc["speaker_label"]

            for u in result.utterances:
                emoji = _speaker_emoji(u.speaker, speaker_map)
                ts = _format_timestamp(u.start_ms)
                speaker_num = list(speaker_map.keys()).index(u.speaker) + 1
                text_parts.append(f"{emoji} {speaker_label} {speaker_num} [{ts}]\n{u.text}")
            text_for_llm = "\n\n".join(text_parts)
        else:
            text_for_llm = result.text or ""

        if not text_for_llm.strip():
            await message.answer(
                f"🔇 Речь в аудио не обнаружена.\n📁 {safe_file_name}"
            )
            return

        # Save raw text to DB for translation later
        await db.save_raw_text(transcription_id, text_for_llm)

        llm_result = None
        detected_names: dict[str, str] = {}
        if text_for_llm and len(text_for_llm.strip()) > 10:
            await message.answer(
                f"✨ Форматирую текст...\n"
                f"📁 {safe_file_name}\n"
                f"⏱ Длительность: {duration_str}\n"
                f"🤖 Баланс (Текст): {format_openrouter_balance(or_balance)}"
            )
            # Heartbeat for LLM formatting
            heartbeat_active = True
            heartbeat_counter[0] = 0
            heartbeat_task = asyncio.create_task(_heartbeat("Форматирую"))
            detect_task: asyncio.Task | None = None
            try:
                should_detect = (
                    bool(config.openrouter.api_key)
                    and result.speakers_count >= 2
                    and len(extract_meaningful_text(text_for_llm)) >= 10
                )
                if should_detect:
                    # Resolve models once before parallel launch to avoid duplicate /v1/models calls
                    resolved_models = await _get_models(llm_mode)
                    detect_task = asyncio.create_task(
                        detect_speaker_names(
                            text_for_llm,
                            result.speakers_count,
                            mode=llm_mode,
                            models=resolved_models,
                        )
                    )
                    llm_result = await format_with_llm(
                        text_for_llm,
                        result.language,
                        duration,
                        mode=llm_mode,
                        models=resolved_models,
                    )
                    # Wait at most DETECT_POST_FORMAT_TIMEOUT past formatting so detection never blocks delivery
                    try:
                        detected_names = await asyncio.wait_for(
                            detect_task, timeout=DETECT_POST_FORMAT_TIMEOUT
                        )
                    except (asyncio.TimeoutError, Exception):
                        detected_names = {}
                else:
                    llm_result = await format_with_llm(
                        text_for_llm, result.language, duration, mode=llm_mode
                    )
            finally:
                if detect_task is not None and not detect_task.done():
                    detect_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await detect_task
                heartbeat_active = False
                heartbeat_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await heartbeat_task

        # Format, persist canonical text BEFORE sending buttons, and deliver result
        formatted = format_transcription(
            result, file_name, duration_str,
            llm_text=llm_result.formatted_text if llm_result and not llm_result.error else None,
            llm_model=llm_result.model_used if llm_result and not llm_result.error else None,
        )
        await db.save_formatted_text(transcription_id, formatted)

        if detected_names:
            ai_sources = {k: "ai" for k in detected_names}
            await db.save_speaker_names(transcription_id, detected_names, ai_sources)
            plain_output = apply_speaker_names(formatted, detected_names, escape_html=False)
            html_output = html.escape(plain_output, quote=False)
            has_custom_names = True
        else:
            plain_output = formatted
            html_output = html.escape(plain_output, quote=False)
            has_custom_names = False

        parts = split_message(html_output)
        final_keyboard = build_transcription_keyboard(
            transcription_id,
            result.language,
            result.speakers_count,
            has_custom_names=has_custom_names,
        )
        await send_chunked_messages(
            message.answer,
            parts,
            final_reply_markup=final_keyboard,
        )

        # Export to .txt for long transcriptions
        if len(plain_output) > 4000:
            TEMP_DIR.mkdir(parents=True, exist_ok=True)
            safe_doc_name = sanitize_filename(file_name, fallback=f"transcription_{transcription_id}")
            txt_path = str(TEMP_DIR / f"transcription_{transcription_id}_{uuid.uuid4().hex}.txt")
            try:
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(plain_output)
                from aiogram.types import FSInputFile
                doc = FSInputFile(txt_path, filename=f"{safe_doc_name}_расшифровка.txt")
                await message.answer_document(
                    doc,
                    caption="📄 Полная расшифровка в текстовом файле"
                )
            finally:
                cleanup_temp_file(txt_path)

        logger.info(
            "Transcription done: user=%s, file=%s, type=%s, duration=%.1fs, "
            "speakers=%d, lang=%s, llm=%s, task=%d",
            message.from_user.id, file_name, file_type, duration,
            result.speakers_count, result.language,
            llm_result.model_used if llm_result else "none",
            transcription_id,
        )

    except asyncio.CancelledError:
        if transcription_id is not None and not stt_completed:
            with contextlib.suppress(Exception):
                await db.fail_transcription(transcription_id)
        raise
    except RuntimeError as e:
        logger.error("Audio processing error: %s", e)
        if transcription_id is not None and not stt_completed:
            await db.fail_transcription(transcription_id)
        await message.answer(
            f"❌ Ошибка при обработке файла:\n{html.escape(str(e)[:200], quote=False)}"
        )
    except Exception as e:
        logger.exception("Unexpected error processing media: %s", e)
        if transcription_id is not None and not stt_completed:
            await db.fail_transcription(transcription_id)
        await message.answer(
            "❌ Произошла непредвиденная ошибка при обработке файла.\n"
            "Попробуйте ещё раз или обратитесь к администратору."
        )
    finally:
        # Clean up temp files
        cleanup_temp_file(input_path)
        if wav_path:
            cleanup_temp_file(wav_path)


# ─── Generic Media Handler ──────────────────────────────────────────

async def _handle_media_item(
    message: Message,
    media_obj,
    file_type: str,
    default_name: str,
    kwargs: dict,
    suffix: str | None = None,
    check_format: bool = False
) -> None:
    """Generic handler for validating, downloading, and processing media."""
    await clear_active_naming_state(message.bot, kwargs.get("state"))

    config = kwargs.get("config") or load_config()
    if not await is_user_authorized(message, config):
        return

    file_name = getattr(media_obj, "file_name", None) or default_name

    if check_format and not is_supported_format(file_name):
        supported = ", ".join(sorted(
            ext.lstrip(".").upper() for ext in ALL_MEDIA_EXTENSIONS
        ))
        await message.answer(
            f"❌ Формат файла не поддерживается.\n\n"
            f"Поддерживаемые форматы:\n{supported}"
        )
        return

    file_size = getattr(media_obj, "file_size", 0) or 0
    if file_size > config.app.max_file_size:
        max_mb = config.app.max_file_size / (1024 * 1024)
        await message.answer(f"❌ Файл слишком большой. Максимум: {max_mb:.0f} МБ")
        return

    size_str = f" ({format_file_size(file_size)})" if file_size else ""
    safe_file_name = html.escape(file_name, quote=False)
    type_display = {
        "voice": "Голосовое сообщение",
        "video_note": "Видеосообщение",
        "video": "Видео",
        "audio": "Аудиофайл",
    }.get(file_type, f"Файл «{safe_file_name}»")

    await message.answer(f"⏳ {type_display} получено{size_str}, обрабатываю...")

    try:
        # Determine actual suffix
        if suffix is None:
            suffix = Path(file_name).suffix
        if not suffix:
            suffix = {
                "voice": ".ogg",
                "video_note": ".mp4",
                "video": ".mp4",
                "audio": ".mp3",
            }.get(file_type, "")

        input_path, dl_time = await _download_telegram_file(
            message.bot,
            media_obj.file_id,
            suffix=suffix,
            max_file_size=config.app.max_file_size,
        )
        if not file_size:
            with contextlib.suppress(OSError):
                file_size = Path(input_path).stat().st_size
        actual_file_type = get_file_type(file_name) if file_type == "document" else file_type

        await _process_media(message, input_path, file_name, actual_file_type, file_size, dl_time, **kwargs)
        
    except FileTooLargeError:
        max_mb = config.app.max_file_size / (1024 * 1024)
        await message.answer(f"❌ Файл слишком большой. Максимум: {max_mb:.0f} МБ")
    except Exception as e:
        from bot.main import redact_bot_tokens
        logger.error(
            "FATAL ERROR in handle_%s: %s",
            file_type,
            redact_bot_tokens(str(e)),
            exc_info=True,
        )
        await message.answer("❌ Произошла ошибка при скачивании файла.")


# ─── Route Handlers ─────────────────────────────────────────────────

@router.message(F.voice)
async def handle_voice(message: Message, **kwargs) -> None:
    """Handle voice messages (audio notes)."""
    await _handle_media_item(
        message, message.voice, "voice", "Голосовое сообщение", kwargs, suffix=".ogg"
    )

@router.message(F.video_note)
async def handle_video_note(message: Message, **kwargs) -> None:
    """Handle video notes (circle videos)."""
    await _handle_media_item(
        message, message.video_note, "video_note", "Видеосообщение (кружок)", kwargs, suffix=".mp4"
    )

@router.message(F.video)
async def handle_video(message: Message, **kwargs) -> None:
    """Handle video files sent as video messages."""
    await _handle_media_item(
        message, message.video, "video", "video.mp4", kwargs
    )

@router.message(F.audio)
async def handle_audio(message: Message, **kwargs) -> None:
    """Handle audio files (music, podcasts, etc.)."""
    await _handle_media_item(
        message, message.audio, "audio", "audio.mp3", kwargs
    )

@router.message(F.document)
async def handle_document(message: Message, **kwargs) -> None:
    """Handle uploaded documents — only process supported audio/video formats."""
    await _handle_media_item(
        message, message.document, "document", "file", kwargs, check_format=True
    )


# ─── Speaker Naming FSM & Callbacks ─────────────────────────────────


def _parse_int_field(parts: list[str], index: int) -> int | None:
    try:
        return int(parts[index])
    except (IndexError, ValueError):
        return None


def _can_access_transcription(record: dict, user_id: int, admin_id: int) -> bool:
    return user_id == admin_id or record.get("user_id") == user_id


def _resolve_callback_chat_id(callback: CallbackQuery) -> int:
    """Resolve chat_id safely even when callback.message is InaccessibleMessage (>48h) or None."""
    msg = getattr(callback, "message", None)
    chat = getattr(msg, "chat", None) if msg is not None else None
    if chat is not None and getattr(chat, "id", None) is not None:
        return chat.id
    return callback.from_user.id


def _resolve_message_chat_id(message: Message) -> int:
    chat = getattr(message, "chat", None)
    if chat is not None and getattr(chat, "id", None) is not None:
        return chat.id
    return message.from_user.id


async def _remove_message_keyboard(bot: Bot | None, chat_id: int | None, message_id: int | None) -> None:
    if bot is None or chat_id is None or message_id is None:
        return
    try:
        await bot.edit_message_reply_markup(
            chat_id=chat_id,
            message_id=message_id,
            reply_markup=None,
        )
    except Exception:
        pass


async def _send_speaker_prompt(
    bot: Bot,
    chat_id: int,
    state: FSMContext,
    transcription_id: int,
    step: int,
    draft_names: dict[str, str],
    snippets: dict[str, str],
    draft_sources: dict[str, str] | None = None,
) -> None:
    """Send the step-by-step prompt for speaker `step` and record its message ID."""
    emoji = speaker_color_for_number(step)
    header = f"Кто {emoji} Спикер {step}?"
    current_name = draft_names.get(str(step))
    current_source = (draft_sources or {}).get(str(step))
    if current_name:
        escaped_name = html.escape(current_name, quote=False)
        if current_source == "ai":
            header += f" (сейчас: {escaped_name} — определил ИИ)"
        else:
            header += f" (сейчас: {escaped_name})"

    lines = [header]
    snippet = snippets.get(str(step))
    if snippet:
        lines.append(f"💬 «{html.escape(snippet, quote=False)}»")
    lines.append("\nВведите имя (до 50 символов) или нажмите «Пропустить»:")

    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text="⏭ Пропустить",
                callback_data=f"rename_skip:{transcription_id}:{step}",
            ),
            InlineKeyboardButton(
                text="❌ Отмена",
                callback_data=f"rename_cancel:{transcription_id}",
            ),
        ]
    ]
    if current_name:
        rows.append(
            [
                InlineKeyboardButton(
                    text="🗑 Сбросить имя",
                    callback_data=f"rename_clear:{transcription_id}:{step}",
                )
            ]
        )

    keyboard = InlineKeyboardMarkup(inline_keyboard=rows)
    try:
        sent = await bot.send_message(chat_id=chat_id, text="\n".join(lines), reply_markup=keyboard)
    except Exception as e:
        logger.exception("Failed to send speaker naming prompt (step=%d): %s", step, e)
        if await state.get_state() == SpeakerNamingStates.waiting_for_name.state:
            current = await state.get_data()
            if (
                current.get("transcription_id") == transcription_id
                and current.get("current_step") == step
            ):
                await state.clear()
                with contextlib.suppress(Exception):
                    await bot.send_message(
                        chat_id=chat_id,
                        text="❌ Не удалось отправить вопрос для именования спикеров. Диалог отменён — попробуйте снова.",
                    )
        return

    # Only record prompt_message_id if this dialog and step are still active
    if await state.get_state() == SpeakerNamingStates.waiting_for_name.state:
        current = await state.get_data()
        if (
            current.get("transcription_id") == transcription_id
            and current.get("current_step") == step
        ):
            await state.update_data(
                prompt_chat_id=sent.chat.id if getattr(sent, "chat", None) else chat_id,
                prompt_message_id=getattr(sent, "message_id", None),
            )


async def _finalize_speaker_naming(
    bot: Bot,
    chat_id: int,
    snapshot: dict,
) -> None:
    """Complete the naming dialog using pre-cleared FSM snapshot and deliver updated output."""
    transcription_id: int = snapshot["transcription_id"]
    draft_names: dict[str, str] = dict(snapshot.get("draft_names") or {})
    initial_names: dict[str, str] = dict(snapshot.get("initial_names") or {})
    draft_sources: dict[str, str] = dict(snapshot.get("draft_sources") or {})
    initial_sources: dict[str, str] = dict(snapshot.get("initial_sources") or {})
    touched_speakers = list(snapshot.get("touched_speakers") or [])

    if draft_names == initial_names and draft_sources == initial_sources:
        await bot.send_message(chat_id=chat_id, text="Имена не изменены.")
        return

    db = get_db()
    record = await db.get_transcription(transcription_id)
    base_text = (record.get("formatted_text") or record.get("raw_text")) if record else None
    if not base_text:
        await bot.send_message(
            chat_id=chat_id,
            text="⏳ Текст этой расшифровки уже удалён по сроку хранения (180 дней).",
        )
        return

    # Fall back to diff keys if an older snapshot lacks touched_speakers
    if not touched_speakers:
        touched_speakers = list(
            set(draft_names.keys())
            | set(initial_names.keys())
            | set(draft_sources.keys())
            | set(initial_sources.keys())
        )

    merged_names, _merged_sources = await db.apply_manual_speaker_updates(
        transcription_id, draft_names, draft_sources, touched_speakers
    )

    if draft_names == initial_names:
        await bot.send_message(chat_id=chat_id, text="Имена подтверждены.")
        return

    plain_updated = apply_speaker_names(base_text, merged_names, escape_html=False)
    html_updated = html.escape(plain_updated, quote=False)

    parts = split_message(html_updated, max_len=4096)
    keyboard = build_transcription_keyboard(
        transcription_id,
        record.get("language"),
        record.get("speakers_count") or 0,
        has_custom_names=bool(merged_names),
    )

    try:
        await send_chunked_messages(
            lambda text, reply_markup=None: bot.send_message(
                chat_id=chat_id, text=text, reply_markup=reply_markup
            ),
            parts,
            final_reply_markup=keyboard,
        )

        if len(plain_updated) > 4000:
            TEMP_DIR.mkdir(parents=True, exist_ok=True)
            safe_doc_name = sanitize_filename(
                record.get("file_name"), fallback=f"transcription_{transcription_id}"
            )
            txt_path = str(
                TEMP_DIR / f"transcription_{transcription_id}_named_{uuid.uuid4().hex}.txt"
            )
            try:
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(plain_updated)
                doc = FSInputFile(txt_path, filename=f"{safe_doc_name}_расшифровка.txt")
                await bot.send_document(
                    chat_id=chat_id,
                    document=doc,
                    caption="📄 Обновлённая расшифровка в текстовом файле",
                )
            finally:
                cleanup_temp_file(txt_path)
    except Exception as e:
        logger.exception("Failed to send renamed transcription %s: %s", transcription_id, e)
        try:
            await bot.send_message(
                chat_id=chat_id,
                text="❌ Не удалось отправить обновлённую расшифровку. Попробуйте ещё раз.",
            )
        except Exception:
            pass


@router.callback_query(F.data.startswith("rename_start:"))
async def handle_rename_start(callback: CallbackQuery, state: FSMContext, **kwargs) -> None:
    """Start or restart step-by-step speaker naming for a transcription."""
    config = kwargs.get("config") or load_config()
    transcription_id = _parse_int_field(callback.data.split(":"), 1)
    if transcription_id is None:
        await callback.answer("❌ Некорректный идентификатор расшифровки.", show_alert=True)
        return

    if not await is_user_id_authorized(callback.from_user.id, config):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    db = get_db()
    record = await db.get_transcription(transcription_id)
    if record and not _can_access_transcription(record, callback.from_user.id, config.bot.admin_id):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    chat_id = _resolve_callback_chat_id(callback)
    if not record or (not record.get("formatted_text") and not record.get("raw_text")):
        await callback.answer()
        await callback.bot.send_message(
            chat_id=chat_id,
            text="⏳ Текст этой расшифровки уже удалён по сроку хранения (180 дней) либо недоступен.",
        )
        return

    speakers_count = record.get("speakers_count") or 0
    if speakers_count < 2:
        await callback.answer(
            "Именование доступно только для записей с 2 и более спикерами.",
            show_alert=True,
        )
        return

    # Capture old prompt coords and commit new FSM state BEFORE any Telegram keyboard-removal I/O
    prev_state = await state.get_state()
    prev_data = await state.get_data() if prev_state is not None else {}
    old_prompt_chat_id = prev_data.get("prompt_chat_id")
    old_prompt_message_id = prev_data.get("prompt_message_id")

    snippet_source = record.get("raw_text") or record.get("formatted_text")
    snippets: dict[str, str] = {}
    for n in range(1, speakers_count + 1):
        snippet = extract_speaker_snippet(snippet_source, n, max_len=100)
        if snippet:
            snippets[str(n)] = snippet

    saved_names = dict(record.get("speaker_names") or {})
    saved_sources = dict(record.get("speaker_names_sources") or {})
    await state.set_state(SpeakerNamingStates.waiting_for_name)
    await state.set_data(
        {
            "transcription_id": transcription_id,
            "current_step": 1,
            "speakers_count": speakers_count,
            "draft_names": dict(saved_names),
            "initial_names": dict(saved_names),
            "draft_sources": dict(saved_sources),
            "initial_sources": dict(saved_sources),
            "touched_speakers": [],
            "snippets": snippets,
            "prompt_chat_id": None,
            "prompt_message_id": None,
        }
    )

    if old_prompt_chat_id is not None and old_prompt_message_id is not None:
        await _remove_message_keyboard(callback.bot, old_prompt_chat_id, old_prompt_message_id)

    await callback.answer()
    await _send_speaker_prompt(
        callback.bot,
        chat_id,
        state,
        transcription_id=transcription_id,
        step=1,
        draft_names=dict(saved_names),
        snippets=snippets,
        draft_sources=dict(saved_sources),
    )


@router.callback_query(F.data.startswith("rename_skip:"))
async def handle_rename_skip(callback: CallbackQuery, state: FSMContext, **kwargs) -> None:
    """Skip naming the current speaker and advance to the next step atomically."""
    config = kwargs.get("config") or load_config()
    if not await is_user_id_authorized(callback.from_user.id, config):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    parts = callback.data.split(":")
    transcription_id = _parse_int_field(parts, 1)
    step = _parse_int_field(parts, 2)
    if transcription_id is None or step is None:
        await callback.answer("❌ Некорректные данные кнопки.", show_alert=True)
        return

    current_state = await state.get_state()
    data = await state.get_data()
    if (
        current_state != SpeakerNamingStates.waiting_for_name.state
        or data.get("transcription_id") != transcription_id
        or data.get("current_step") != step
    ):
        await callback.answer(
            "⏳ Эта кнопка устарела. Нажмите «🏷 Назвать спикеров» снова.",
            show_alert=True,
        )
        return

    prompt_chat_id = data.get("prompt_chat_id")
    prompt_message_id = data.get("prompt_message_id")
    speakers_count = data["speakers_count"]
    draft_names = dict(data.get("draft_names") or {})
    draft_sources = dict(data.get("draft_sources") or {})
    snippets = dict(data.get("snippets") or {})
    chat_id = _resolve_callback_chat_id(callback)

    # Commit FSM transition BEFORE any Telegram network await to prevent double-tap races
    if step >= speakers_count:
        snapshot = dict(data)
        await state.clear()
        await _remove_message_keyboard(callback.bot, prompt_chat_id, prompt_message_id)
        await callback.answer()
        await _finalize_speaker_naming(callback.bot, chat_id, snapshot)
    else:
        await state.update_data(
            current_step=step + 1,
            draft_names=draft_names,
            draft_sources=draft_sources,
            prompt_chat_id=None,
            prompt_message_id=None,
        )
        await _remove_message_keyboard(callback.bot, prompt_chat_id, prompt_message_id)
        await callback.answer()
        await _send_speaker_prompt(
            callback.bot,
            chat_id,
            state,
            transcription_id=transcription_id,
            step=step + 1,
            draft_names=draft_names,
            snippets=snippets,
            draft_sources=draft_sources,
        )


@router.callback_query(F.data.startswith("rename_clear:"))
async def handle_rename_clear(callback: CallbackQuery, state: FSMContext, **kwargs) -> None:
    """Clear the saved name for the current speaker and advance to the next step atomically."""
    config = kwargs.get("config") or load_config()
    if not await is_user_id_authorized(callback.from_user.id, config):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    parts = callback.data.split(":")
    transcription_id = _parse_int_field(parts, 1)
    step = _parse_int_field(parts, 2)
    if transcription_id is None or step is None:
        await callback.answer("❌ Некорректные данные кнопки.", show_alert=True)
        return

    current_state = await state.get_state()
    data = await state.get_data()
    if (
        current_state != SpeakerNamingStates.waiting_for_name.state
        or data.get("transcription_id") != transcription_id
        or data.get("current_step") != step
    ):
        await callback.answer(
            "⏳ Эта кнопка устарела. Нажмите «🏷 Назвать спикеров» снова.",
            show_alert=True,
        )
        return

    prompt_chat_id = data.get("prompt_chat_id")
    prompt_message_id = data.get("prompt_message_id")
    speakers_count = data["speakers_count"]
    draft_names = dict(data.get("draft_names") or {})
    draft_sources = dict(data.get("draft_sources") or {})
    touched = list(data.get("touched_speakers") or [])
    step_key = str(step)
    draft_names.pop(step_key, None)
    draft_sources.pop(step_key, None)
    if step_key not in touched:
        touched.append(step_key)
    snippets = dict(data.get("snippets") or {})
    chat_id = _resolve_callback_chat_id(callback)

    # Commit FSM transition BEFORE any Telegram network await to prevent double-tap races
    if step >= speakers_count:
        snapshot = dict(data)
        snapshot["draft_names"] = draft_names
        snapshot["draft_sources"] = draft_sources
        snapshot["touched_speakers"] = touched
        await state.clear()
        await _remove_message_keyboard(callback.bot, prompt_chat_id, prompt_message_id)
        await callback.answer()
        await _finalize_speaker_naming(callback.bot, chat_id, snapshot)
    else:
        await state.update_data(
            current_step=step + 1,
            draft_names=draft_names,
            draft_sources=draft_sources,
            touched_speakers=touched,
            prompt_chat_id=None,
            prompt_message_id=None,
        )
        await _remove_message_keyboard(callback.bot, prompt_chat_id, prompt_message_id)
        await callback.answer()
        await _send_speaker_prompt(
            callback.bot,
            chat_id,
            state,
            transcription_id=transcription_id,
            step=step + 1,
            draft_names=draft_names,
            snippets=snippets,
            draft_sources=draft_sources,
        )


@router.callback_query(F.data.startswith("rename_cancel:"))
async def handle_rename_cancel(callback: CallbackQuery, state: FSMContext, **kwargs) -> None:
    """Cancel an active speaker-naming dialog without persisting draft changes."""
    config = kwargs.get("config") or load_config()
    if not await is_user_id_authorized(callback.from_user.id, config):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    transcription_id = _parse_int_field(callback.data.split(":"), 1)
    if transcription_id is None:
        await callback.answer("❌ Некорректные данные кнопки.", show_alert=True)
        return

    current_state = await state.get_state()
    data = await state.get_data()
    if (
        current_state != SpeakerNamingStates.waiting_for_name.state
        or data.get("transcription_id") != transcription_id
    ):
        await callback.answer(
            "⏳ Эта кнопка устарела. Нажмите «🏷 Назвать спикеров» снова.",
            show_alert=True,
        )
        return

    # clear_active_naming_state clears FSM before Telegram network I/O
    await clear_active_naming_state(callback.bot, state)
    await callback.answer()
    await callback.bot.send_message(
        chat_id=_resolve_callback_chat_id(callback),
        text="❌ Именование спикеров отменено.",
    )


@router.message(StateFilter(SpeakerNamingStates.waiting_for_name), F.text.startswith("/"))
async def handle_rename_command_interrupt(message: Message, state: FSMContext) -> None:
    """Cancel active naming dialog on any unhandled slash command (e.g. non-admin /stats, /cancel)."""
    await clear_active_naming_state(message.bot, state)
    await message.answer("❌ Именование спикеров отменено.")


@router.message(StateFilter(SpeakerNamingStates.waiting_for_name), F.text)
async def handle_rename_text_input(message: Message, state: FSMContext, **kwargs) -> None:
    """Validate and record a speaker name entered during the step-by-step dialog."""
    if message.from_user is None:
        return
    config = kwargs.get("config") or load_config()
    if not await is_user_id_authorized(message.from_user.id, config):
        await clear_active_naming_state(message.bot, state)
        await message.answer("❌ У вас нет доступа к боту.")
        return

    # Re-verify active state after auth DB await in case state was concurrently cleared
    if await state.get_state() != SpeakerNamingStates.waiting_for_name.state:
        return

    cleaned_name, error = validate_speaker_name(message.text)
    if error is not None or cleaned_name is None:
        await message.answer(error or "❌ Некорректное имя спикера.")
        return

    data = await state.get_data()
    if "transcription_id" not in data or "current_step" not in data:
        await state.clear()
        return

    transcription_id = data["transcription_id"]
    step = data["current_step"]
    speakers_count = data["speakers_count"]
    prompt_chat_id = data.get("prompt_chat_id")
    prompt_message_id = data.get("prompt_message_id")
    draft_names = dict(data.get("draft_names") or {})
    draft_sources = dict(data.get("draft_sources") or {})
    touched = list(data.get("touched_speakers") or [])
    step_key = str(step)
    draft_names[step_key] = cleaned_name
    draft_sources[step_key] = "manual"
    if step_key not in touched:
        touched.append(step_key)
    snippets = dict(data.get("snippets") or {})
    chat_id = _resolve_message_chat_id(message)

    # Commit FSM transition BEFORE any Telegram network await to prevent rapid-message races
    if step >= speakers_count:
        snapshot = dict(data)
        snapshot["draft_names"] = draft_names
        snapshot["draft_sources"] = draft_sources
        snapshot["touched_speakers"] = touched
        await state.clear()
        await _remove_message_keyboard(message.bot, prompt_chat_id, prompt_message_id)
        await _finalize_speaker_naming(message.bot, chat_id, snapshot)
    else:
        await state.update_data(
            current_step=step + 1,
            draft_names=draft_names,
            draft_sources=draft_sources,
            touched_speakers=touched,
            prompt_chat_id=None,
            prompt_message_id=None,
        )
        await _remove_message_keyboard(message.bot, prompt_chat_id, prompt_message_id)
        await _send_speaker_prompt(
            message.bot,
            chat_id,
            state,
            transcription_id=transcription_id,
            step=step + 1,
            draft_names=draft_names,
            snippets=snippets,
            draft_sources=draft_sources,
        )


# ─── Action Items Callback Handler ──────────────────────────────────

@router.callback_query(F.data.startswith("action_items:"))
async def handle_action_items_callback(
    callback: CallbackQuery, state: FSMContext | None = None, **kwargs
) -> None:
    """Handle '📋 Решения и задачи' button click."""
    config = kwargs.get("config") or load_config()
    transcription_id = _parse_int_field(callback.data.split(":"), 1)
    if transcription_id is None:
        await callback.answer("❌ Некорректный идентификатор расшифровки.", show_alert=True)
        return

    if not await is_user_id_authorized(callback.from_user.id, config):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    db = get_db()
    record = await db.get_transcription(transcription_id)
    if record and not _can_access_transcription(record, callback.from_user.id, config.bot.admin_id):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    # Acquire per-(user_id, transcription_id) duplicate-click guard AFTER auth/ownership
    # and BEFORE clearing FSM or issuing any Telegram/OpenRouter network await.
    lock_key = (callback.from_user.id, transcription_id)
    if lock_key in _active_action_items_requests:
        await callback.answer("⏳ Уже анализирую эту запись...")
        return
    _active_action_items_requests.add(lock_key)

    status_msg = None
    status_deleted = False
    chat_id = _resolve_callback_chat_id(callback)
    try:
        await clear_active_naming_state(callback.bot, state)

        source_text = (record.get("raw_text") or record.get("formatted_text")) if record else None
        if not source_text:
            await callback.answer()
            await callback.bot.send_message(
                chat_id=chat_id,
                text="⏳ Текст этой расшифровки уже удалён по сроку хранения (180 дней) либо недоступен.",
            )
            return

        language = record.get("language") or ""
        if len(extract_meaningful_text(source_text)) < 10:
            await callback.answer()
            await callback.bot.send_message(
                chat_id=chat_id,
                text=get_action_items_empty_note(language),
            )
            return

        if not config.openrouter.api_key:
            await callback.answer()
            await callback.bot.send_message(
                chat_id=chat_id,
                text="❌ Не удалось выделить решения и задачи: не настроен API-ключ OpenRouter.",
            )
            return

        await callback.answer("⏳ Анализирую запись...")
        status_msg = await callback.bot.send_message(
            chat_id=chat_id,
            text="✨ Анализирую запись и выделяю решения и задачи...",
        )

        user = await db.get_user(callback.from_user.id)
        llm_mode = user.get("llm_mode", "paid") if user else "paid"
        speakers_count = record.get("speakers_count") or 0

        extraction = await extract_meeting_action_items(
            source_text,
            language=language,
            speakers_count=speakers_count,
            saved_speaker_names=record.get("speaker_names") or {},
            saved_speaker_sources=record.get("speaker_names_sources") or {},
            mode=llm_mode,
        )

        if extraction.error:
            await status_msg.edit_text(
                f"❌ Не удалось выделить решения и задачи: {html.escape(extraction.error, quote=False)}"
            )
            return

        detected_for_db = extraction.detected_speakers if speakers_count >= 2 else {}
        current_names, current_sources, newly_saved = await db.merge_ai_speaker_names(
            transcription_id, detected_for_db
        )

        mismatch_notices: list[tuple[str, str, str]] = []
        if speakers_count >= 2 and extraction.detected_speakers:
            for sp_num in sorted(
                extraction.detected_speakers.keys(),
                key=lambda x: int(x) if x.isdigit() else 999,
            ):
                ai_name = extraction.detected_speakers[sp_num]
                if (
                    current_sources.get(sp_num) == "manual"
                    and sp_num in current_names
                    and ai_name.strip().casefold() != current_names[sp_num].strip().casefold()
                ):
                    mismatch_notices.append((sp_num, ai_name, current_names[sp_num]))

        plain_output = render_action_items(
            extraction,
            language=language,
            effective_speaker_names=current_names,
            newly_saved_names=newly_saved,
            mismatch_notices=mismatch_notices,
        )
        html_output = html.escape(plain_output, quote=False)
        parts = split_message(html_output, max_len=4096)

        # Best-effort deletion of temporary status so cleanup errors never discard completed output
        try:
            await status_msg.delete()
        except Exception:
            pass
        status_deleted = True
        await send_chunked_messages(
            lambda text, reply_markup=None: callback.bot.send_message(
                chat_id=chat_id, text=text, reply_markup=reply_markup
            ),
            parts,
        )

        if len(plain_output) > 4000:
            safe_doc_name = sanitize_filename(
                record.get("file_name"), fallback=f"transcription_{transcription_id}"
            )
            txt_path = str(
                TEMP_DIR / f"action_items_{transcription_id}_{uuid.uuid4().hex}.txt"
            )
            try:
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(plain_output)
                doc = FSInputFile(txt_path, filename=f"{safe_doc_name}_итоги.txt")
                await callback.bot.send_document(
                    chat_id=chat_id,
                    document=doc,
                    caption="📄 Полный разбор решений и задач в текстовом файле",
                )
            finally:
                cleanup_temp_file(txt_path)

    except Exception as e:
        logger.exception("Action items extraction failed for %s: %s", transcription_id, e)
        error_text = "❌ Не удалось выделить решения и задачи. Попробуйте ещё раз."
        if status_msg is not None and not status_deleted:
            try:
                await status_msg.edit_text(error_text)
                return
            except Exception:
                pass
        try:
            await callback.bot.send_message(chat_id=chat_id, text=error_text)
        except Exception:
            pass
    finally:
        _active_action_items_requests.discard(lock_key)


# ─── Translation Callback Handler ───────────────────────────────────

@router.callback_query(F.data.startswith("translate_"))
async def handle_translate_callback(
    callback: CallbackQuery, state: FSMContext | None = None, **kwargs
) -> None:
    """Handle 'Translate to Russian' button click."""
    config = kwargs.get("config") or load_config()
    transcription_id = _parse_int_field(callback.data.split("_"), 1)
    if transcription_id is None:
        await callback.answer("❌ Некорректный идентификатор расшифровки.", show_alert=True)
        return

    if not await is_user_id_authorized(callback.from_user.id, config):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    db = get_db()
    record = await db.get_transcription(transcription_id)
    if record and not _can_access_transcription(record, callback.from_user.id, config.bot.admin_id):
        await callback.answer("❌ У вас нет доступа.", show_alert=True)
        return

    chat_id = _resolve_callback_chat_id(callback)
    dialogue_text = record.get("raw_text") if record else None
    if not dialogue_text:
        await callback.answer()
        await callback.bot.send_message(
            chat_id=chat_id,
            text="⏳ Текст этой расшифровки уже удалён по сроку хранения (180 дней) либо недоступен.",
        )
        return

    is_youtube = record.get("file_type") == "youtube"
    if is_youtube and len(dialogue_text) > 4000:
        summary_text = record.get("formatted_text")
        if not summary_text:
            await callback.answer()
            await callback.bot.send_message(
                chat_id=chat_id,
                text="⚠️ Саммари для этой записи недоступно — перевод возможен только для готового саммари.",
            )
            return
        youtube_source_text = summary_text
    else:
        youtube_source_text = dialogue_text

    lock_key = (callback.from_user.id, transcription_id)
    if lock_key in _active_translate_requests:
        await callback.answer("⏳ Перевод уже выполняется, подождите...", show_alert=True)
        return
    _active_translate_requests.add(lock_key)

    status_msg = None
    status_deleted = False
    try:
        await clear_active_naming_state(callback.bot, state)

        # Send temporary status only after confirming source text exists and acquiring lock
        await callback.answer("⏳ Перевожу на русский...")
        status_msg = await callback.bot.send_message(
            chat_id=chat_id,
            text="✨ Перевожу текст на русский...",
        )

        user = await db.get_user(callback.from_user.id)
        llm_mode = user.get("llm_mode", "paid") if user else "paid"

        if is_youtube:
            llm_result = await translate_youtube_text(youtube_source_text, mode=llm_mode)
        else:
            speaker_names = record.get("speaker_names") or {}
            if speaker_names:
                dialogue_text = apply_speaker_names(
                    dialogue_text, speaker_names, escape_html=False
                )
            # Call LLM with translation mode
            llm_result = await format_with_llm(
                dialogue_text,
                language=record.get("language") or "",
                target_language="ru",
                mode=llm_mode,
            )

        if llm_result.error:
            await status_msg.edit_text(
                f"❌ Ошибка перевода: {html.escape(llm_result.error, quote=False)}"
            )
            return

        # Escape translated text for global ParseMode.HTML
        translated_header = (
            "🇷🇺 <b>Перевод на русский</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
        )
        escaped_translation = html.escape(llm_result.formatted_text, quote=False)
        full_translated = translated_header + escaped_translation

        parts = split_message(full_translated)

        # Best-effort deletion of temporary status so cleanup errors never discard completed output
        try:
            await status_msg.delete()
        except Exception:
            pass
        status_deleted = True
        await send_chunked_messages(
            lambda text, reply_markup=None: callback.bot.send_message(
                chat_id=chat_id, text=text, reply_markup=reply_markup
            ),
            parts,
        )

    except Exception as e:
        logger.exception("Translation failed: %s", e)
        if status_msg is not None and not status_deleted:
            try:
                await status_msg.edit_text("❌ Извините, не удалось выполнить перевод.")
                return
            except Exception:
                pass
        with contextlib.suppress(Exception):
            await callback.bot.send_message(
                chat_id=chat_id,
                text="❌ Извините, не удалось выполнить перевод.",
            )
    finally:
        _active_translate_requests.discard(lock_key)
