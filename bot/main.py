"""Main entry point for the VoiceToText Telegram bot."""

import asyncio
import contextlib
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from bot.config import load_config
from bot.database.db import Database, get_db

RAW_TEXT_RETENTION_DAYS = 180
CLEANUP_INTERVAL_SECONDS = 86400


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
    config = load_config()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, config.app.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    logger = logging.getLogger(__name__)
    
    # Silence noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    # Initialize database
    db = get_db()
    await db.init()
    logger.info("Database initialized")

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

    # Register routers (media.router MUST stay last because it owns waiting_for_name catch-all)
    from bot.handlers import start, admin, youtube, media
    dp.include_router(start.router)
    dp.include_router(admin.router)
    dp.include_router(youtube.router)
    dp.include_router(media.router)

    cleanup_task = asyncio.create_task(_periodic_raw_text_cleanup(db))

    # Start polling
    logger.info("Bot starting...")
    try:
        await dp.start_polling(bot)
    finally:
        cleanup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cleanup_task
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
