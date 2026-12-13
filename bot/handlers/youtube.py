"""YouTube link intake and subtitle-processing handler."""

import asyncio
import contextlib
import html
import logging
import time
import uuid
from pathlib import Path

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import FSInputFile, Message

from bot.config import load_config
from bot.database.db import get_db
from bot.handlers.media import (
    build_transcription_keyboard,
    clear_active_naming_state,
    send_chunked_messages,
)
from bot.services.audio import TEMP_DIR, cleanup_temp_file, format_duration
from bot.services.auth import is_user_authorized
from bot.services.formatter import (
    format_openrouter_balance,
    get_openrouter_balance,
    summarize_youtube_subtitles,
)
from bot.services.transcriber import LOCALIZATIONS, _get_language_name, split_message
from bot.services.youtube import (
    YouTubeAuthError,
    YouTubeDurationExceededError,
    YouTubeFetchError,
    YouTubeLiveStreamError,
    YouTubeNoSubtitlesError,
    YouTubeVideoUnavailableError,
    contains_youtube_link,
    fetch_youtube_subtitles,
    parse_youtube_message,
    sanitize_filename,
)

logger = logging.getLogger(__name__)

router = Router(name="youtube")

LONG_SUBTITLES_THRESHOLD = 4000
YOUTUBE_AUTH_ALERT_COOLDOWN_SECONDS = 12 * 3600.0
_last_youtube_auth_alert_at: float | None = None


async def _maybe_notify_admin_youtube_auth(
    bot,
    admin_id: int,
    reason: str,
    *,
    now: float | None = None,
) -> bool:
    """Send a rate-limited Telegram alert to admin when YouTube cookies fail or expire."""
    global _last_youtube_auth_alert_at

    if not bot or not admin_id:
        return False

    current = time.monotonic() if now is None else now
    if (
        _last_youtube_auth_alert_at is not None
        and (current - _last_youtube_auth_alert_at) < YOUTUBE_AUTH_ALERT_COOLDOWN_SECONDS
    ):
        return False

    safe_reason = html.escape(reason[:300], quote=False)
    try:
        await bot.send_message(
            admin_id,
            "⚠️ <b>Проблема с авторизацией YouTube (cookies)</b>\n\n"
            f"Причина: {safe_reason}\n"
            "Проверьте или обновите файл cookies.txt на сервере.",
        )
    except Exception:
        logger.warning("Failed to send YouTube auth alert to admin %s", admin_id, exc_info=True)
        return False

    _last_youtube_auth_alert_at = current
    return True


def _check_cookies_file_readable(cookies_file: str) -> str | None:
    """Return an error reason if a configured cookies file is missing, unreadable, or empty."""
    if not cookies_file:
        return None
    try:
        content = Path(cookies_file).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return f"Не удалось прочитать YOUTUBE_COOKIES_FILE ({exc.__class__.__name__})"
    if not content.strip():
        return "Файл YOUTUBE_COOKIES_FILE пустой"
    return None


def _build_youtube_header(
    title: str,
    duration_str: str,
    language: str,
    llm_model: str | None = None,
) -> str:
    """Build plain-text header for YouTube subtitle summaries."""
    loc = LOCALIZATIONS["ru"] if language == "ru" else LOCALIZATIONS["en"]
    lang_name = _get_language_name(language)
    lines = [
        f"🎬 YouTube: {title}",
        "━━━━━━━━━━━━━━━━━━",
        f"{loc['duration']}: {duration_str}",
        f"{loc['language']}: {lang_name}",
    ]
    if llm_model and llm_model != "none":
        model_short = llm_model.split("/")[-1].split(":")[0]
        lines.append(f"{loc['model']}: {model_short}")
    lines.append("━━━━━━━━━━━━━━━━━━\n")
    return "\n".join(lines) + "\n"


async def _send_subtitles_txt(
    message: Message,
    transcription_id: int,
    title: str,
    text: str,
) -> None:
    """Export full timestamped subtitles as a .txt document and clean up the temp file."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(title, fallback=f"transcription_{transcription_id}")
    txt_path = str(TEMP_DIR / f"youtube_{transcription_id}_{uuid.uuid4().hex}.txt")
    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)
        doc = FSInputFile(txt_path, filename=f"{safe_name}_субтитры.txt")
        await message.answer_document(
            doc,
            caption="📄 Полный текст субтитров с таймкодами",
        )
    finally:
        cleanup_temp_file(txt_path)


@router.message(F.text.func(contains_youtube_link))
async def handle_youtube_link(
    message: Message, state: FSMContext | None = None, **kwargs
) -> None:
    """Handle messages containing a YouTube URL (registered before media.router)."""
    await clear_active_naming_state(message.bot, state)

    config = kwargs.get("config") or load_config()
    if not await is_user_authorized(message, config):
        return

    parsed = parse_youtube_message(message.text)
    if not parsed.video_id:
        await message.answer(
            "ℹ️ Нужна ссылка на конкретное видео YouTube "
            "(например, youtube.com/watch?v=... или youtu.be/...). "
            "Ссылки на каналы и плейлисты без видео не поддерживаются."
        )
        return

    await message.answer("🔍 Получаю субтитры с YouTube...")

    cookies_file = config.app.youtube_cookies_file or None
    if cookies_file:
        cookie_problem = _check_cookies_file_readable(cookies_file)
        if cookie_problem:
            logger.warning("Configured YouTube cookies problem: %s", cookie_problem)
            await _maybe_notify_admin_youtube_auth(
                message.bot, config.bot.admin_id, cookie_problem
            )

    try:
        yt = await fetch_youtube_subtitles(
            parsed.video_id,
            max_duration_seconds=config.app.max_audio_duration,
            cookies_file=cookies_file,
        )
    except YouTubeLiveStreamError:
        await message.answer(
            "❌ Активные и запланированные трансляции YouTube не поддерживаются."
        )
        return
    except YouTubeDurationExceededError as e:
        max_dur = format_duration(config.app.max_audio_duration)
        await message.answer(
            f"❌ Видео слишком длинное ({format_duration(e.duration_seconds)}).\n"
            f"Максимум: {max_dur}"
        )
        return
    except YouTubeNoSubtitlesError:
        await message.answer("ℹ️ У этого видео нет доступных субтитров.")
        return
    except YouTubeVideoUnavailableError:
        await message.answer(
            "❌ Видео недоступно, приватное или требует подтверждения возраста."
        )
        return
    except YouTubeAuthError as e:
        await _maybe_notify_admin_youtube_auth(
            message.bot,
            config.bot.admin_id,
            f"YouTube запросил авторизацию / проверку на бота ({str(e)[:200]})",
        )
        await message.answer(
            "❌ Не удалось получить субтитры с YouTube. Попробуйте позже."
        )
        return
    except YouTubeFetchError:
        await message.answer(
            "❌ Не удалось получить субтитры с YouTube. Попробуйте позже."
        )
        return
    except Exception:
        logger.exception("Unexpected error fetching YouTube subtitles for %s", parsed.video_id)
        await message.answer(
            "❌ Не удалось получить субтитры с YouTube. Попробуйте позже."
        )
        return

    try:
        db = get_db()
        transcription_id = await db.add_transcription(
            user_id=message.from_user.id,
            file_name=yt.title,
            file_type="youtube",
            duration_seconds=yt.duration_seconds,
        )
        await db.complete_transcription(
            transcription_id,
            language=yt.language,
            speakers_count=0,
        )
        await db.save_raw_text(transcription_id, yt.text)

        user = await db.get_user(message.from_user.id)
        llm_mode = user.get("llm_mode", "paid") if user else "paid"

        or_balance = {"remaining": 0.0, "available": False}
        if config.openrouter.api_key:
            or_balance = await get_openrouter_balance(config.openrouter.api_key)

        is_long = len(yt.text) > LONG_SUBTITLES_THRESHOLD
        duration_str = format_duration(yt.duration_seconds)
        safe_title = html.escape(yt.title, quote=False)

        await message.answer(
            f"✨ Обрабатываю субтитры...\n"
            f"🎬 {safe_title}\n"
            f"⏱ Длительность: {duration_str}\n"
            f"🤖 Баланс (Текст): {format_openrouter_balance(or_balance)}"
        )

        heartbeat_active = True
        heartbeat_counter = [0]

        async def _heartbeat() -> None:
            while heartbeat_active:
                await asyncio.sleep(30)
                if not heartbeat_active:
                    break
                heartbeat_counter[0] += 1
                elapsed = heartbeat_counter[0] * 30
                try:
                    await message.answer(f"⏳ Обрабатываю субтитры... ({elapsed}с)\n🎬 {safe_title}")
                except Exception:
                    pass

        heartbeat_task = asyncio.create_task(_heartbeat())
        try:
            llm_result = await summarize_youtube_subtitles(
                yt.text,
                title=yt.title,
                language=yt.language,
                detailed_only=is_long,
                mode=llm_mode,
            )
        finally:
            heartbeat_active = False
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat_task

        if not llm_result.error and llm_result.formatted_text:
            header = _build_youtube_header(
                yt.title, duration_str, yt.language, llm_model=llm_result.model_used
            )
            if is_long:
                await db.save_formatted_text(transcription_id, llm_result.formatted_text)
                chat_plain = header + llm_result.formatted_text
            else:
                summary_title = (
                    LOCALIZATIONS["ru"]["summary_title"]
                    if yt.language == "ru"
                    else LOCALIZATIONS["en"]["summary_title"]
                )
                formatted_body = f"{summary_title}:\n{llm_result.formatted_text}\n\n{yt.text}"
                await db.save_formatted_text(transcription_id, formatted_body)
                chat_plain = header + formatted_body

            keyboard = build_transcription_keyboard(
                transcription_id,
                yt.language,
                speakers_count=0,
                include_translate=True,
            )
        else:
            # Degradation: formatted_text stays NULL; hide translate button for long non-RU videos
            header = _build_youtube_header(yt.title, duration_str, yt.language)
            err_note = f"⚠️ Не удалось создать саммари: {llm_result.error or 'ошибка ИИ'}"
            if is_long:
                chat_plain = header + err_note
                keyboard = build_transcription_keyboard(
                    transcription_id,
                    yt.language,
                    speakers_count=0,
                    include_translate=False,
                )
            else:
                chat_plain = header + f"{err_note}\n\n{yt.text}"
                keyboard = build_transcription_keyboard(
                    transcription_id,
                    yt.language,
                    speakers_count=0,
                    include_translate=True,
                )

        parts = split_message(html.escape(chat_plain, quote=False), max_len=4096)
        await send_chunked_messages(
            message.answer,
            parts,
            final_reply_markup=keyboard,
        )

        if is_long:
            await _send_subtitles_txt(message, transcription_id, yt.title, yt.text)
    except Exception:
        logger.exception("Failed to process/deliver YouTube subtitles for %s", parsed.video_id)
        with contextlib.suppress(Exception):
            await message.answer(
                "❌ Произошла ошибка при обработке или отправке субтитров. Попробуйте ещё раз."
            )
