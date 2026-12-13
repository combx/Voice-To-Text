"""Main entry point for the VoiceToText Telegram bot."""

import asyncio
import contextlib
import logging
import re
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware, Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatType, ParseMode
from aiogram.types import CallbackQuery, Message, TelegramObject
from dotenv import load_dotenv

from bot.config import load_config
from bot.database.db import Database, get_db
from bot.healthcheck import HEARTBEAT_FILE, HEARTBEAT_MAX_AGE_SECONDS, write_heartbeat

RAW_TEXT_RETENTION_DAYS = 180
CLEANUP_INTERVAL_SECONDS = 86400
HEARTBEAT_INTERVAL_SECONDS = 30.0
_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]+")


def redact_bot_tokens(text: str, secret_tokens: tuple[str, ...] = ()) -> str:
    """Mask Telegram bot tokens (both URL-prefixed and bare secrets) in log output."""
    redacted = _BOT_TOKEN_RE.sub("bot<REDACTED>", text)
    for token in secret_tokens:
        if token:
            redacted = redacted.replace(token, "<REDACTED>")
    return redacted


class TelegramTokenRedactingFormatter(logging.Formatter):
    """Log formatter that redacts Telegram bot tokens from messages and tracebacks."""

    def __init__(self, *args, secret_tokens: tuple[str, ...] = (), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._secret_tokens = tuple(t for t in secret_tokens if t)

    def format(self, record: logging.LogRecord) -> str:
        return redact_bot_tokens(super().format(record), self._secret_tokens)


class PrivateChatOnlyMiddleware(BaseMiddleware):
    """Drop updates from non-private chats or missing senders before any router runs."""

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if isinstance(event, Message):
            if event.from_user is None or event.chat.type != ChatType.PRIVATE:
                return None
        elif isinstance(event, CallbackQuery):
            msg = event.message
            chat = getattr(msg, "chat", None) if msg is not None else None
            if event.from_user is None or chat is None or chat.type != ChatType.PRIVATE:
                return None
        return await handler(event, data)


def configure_dispatcher_middlewares(dp: Dispatcher) -> None:
    """Attach private-chat enforcement outer middlewares to the dispatcher."""
    middleware = PrivateChatOnlyMiddleware()
    dp.message.outer_middleware(middleware)
    dp.callback_query.outer_middleware(middleware)


def configure_logging(level_name: str, secret_tokens: tuple[str, ...] = ()) -> None:
    """Configure stdout logging with bot-token redaction."""
    level = getattr(logging, (level_name or "INFO").strip().upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        TelegramTokenRedactingFormatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            secret_tokens=secret_tokens,
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(handler)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


async def _periodic_heartbeat(
    path: Path = HEARTBEAT_FILE,
    interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
) -> None:
    """Periodically touch the heartbeat file so Docker HEALTHCHECK detects frozen event loops."""
    logger = logging.getLogger(__name__)
    while True:
        try:
            write_heartbeat(path)
        except Exception:
            logger.warning("Failed to update heartbeat file %s", path, exc_info=True)
        await asyncio.sleep(interval_seconds)


async def _periodic_raw_text_cleanup(
    db: Database,
    retention_days: int = RAW_TEXT_RETENTION_DAYS,
    interval_seconds: float = CLEANUP_INTERVAL_SECONDS,
) -> None:
    """Periodically clear expired raw_text values from SQLite."""
    logger = logging.getLogger(__name__)
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            cleared = await db.cleanup_old_raw_texts(retention_days)
            if cleared:
                logger.info(
                    "Cleared %d expired raw_text record(s) (>%d days)",
                    cleared,
                    retention_days,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Periodic raw_text cleanup failed")


async def main() -> None:
    """Initialize and start the bot."""
    load_dotenv()
    config = load_config()

    # Configure logging with bot-token redaction
    configure_logging(config.app.log_level, secret_tokens=(config.bot.token,))
    logger = logging.getLogger(__name__)

    # Initialize database
    db = get_db()
    await db.init()
    logger.info("Database initialized")

    stale_jobs = await db.fail_stale_processing_transcriptions()
    if stale_jobs:
        logger.warning(
            "Marked %d interrupted 'processing' transcription(s) as 'failed' on startup",
            stale_jobs,
        )

    from bot.services.audio import cleanup_temp_dir

    removed_tmp = cleanup_temp_dir()
    if removed_tmp:
        logger.info("Removed %d stale temp file(s) on startup", removed_tmp)

    cleared = await db.cleanup_old_raw_texts(RAW_TEXT_RETENTION_DAYS)
    if cleared:
        logger.info(
            "Cleared %d expired raw_text record(s) (>%d days) on startup",
            cleared,
            RAW_TEXT_RETENTION_DAYS,
        )

    from aiogram.client.session.aiohttp import AiohttpSession

    # Session with 5-minute timeout for large files
    session = AiohttpSession(timeout=300)

    # Create bot and dispatcher
    bot = Bot(
        token=config.bot.token,
        session=session,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.workflow_data["config"] = config
    configure_dispatcher_middlewares(dp)

    # Register routers (media.router MUST stay last because it owns waiting_for_name catch-all)
    from bot.handlers import start, admin, youtube, media
    dp.include_router(start.router)
    dp.include_router(admin.router)
    dp.include_router(youtube.router)
    dp.include_router(media.router)

    cleanup_task = asyncio.create_task(_periodic_raw_text_cleanup(db))
    heartbeat_task = asyncio.create_task(_periodic_heartbeat())

    # Start polling (allow 20s to drain finishing handlers inside Docker's 30s stop_grace_period)
    logger.info("Bot starting...")
    try:
        await dp.start_polling(bot, tasks_shutdown_timeout=20.0)
    finally:
        heartbeat_task.cancel()
        cleanup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat_task
        with contextlib.suppress(asyncio.CancelledError):
            await cleanup_task
        with contextlib.suppress(OSError):
            HEARTBEAT_FILE.unlink(missing_ok=True)
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
