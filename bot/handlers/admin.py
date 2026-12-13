"""Admin command handlers."""

import html

from aiogram import Router
from aiogram.filters import Command, BaseFilter
from aiogram.fsm.context import FSMContext
from aiogram.types import Message
from bot.config import load_config
from bot.handlers.media import clear_active_naming_state, send_chunked_messages
from bot.services.transcriber import split_message

class IsAdminFilter(BaseFilter):
    async def __call__(self, message: Message, **kwargs) -> bool:
        if message.from_user is None:
            return False
        config = kwargs.get("config") or load_config()
        return message.from_user.id == config.bot.admin_id

router = Router(name="admin")
router.message.filter(IsAdminFilter())


@router.message(Command("users"))
async def cmd_users(message: Message, state: FSMContext | None = None) -> None:
    """Show list of all users."""
    from bot.database.db import get_db

    await clear_active_naming_state(message.bot, state)

    db = get_db()
    users = await db.get_all_users()

    if not users:
        await message.answer("📋 Пользователей пока нет.")
        return

    status_emoji = {
        "approved": "✅",
        "pending": "⏳",
        "rejected": "❌",
    }

    lines = ["📋 <b>Список пользователей:</b>\n"]
    for user in users:
        emoji = status_emoji.get(user["status"], "❓")
        safe_name = html.escape(str(user.get("full_name") or ""), quote=False)
        safe_username = (
            f"@{html.escape(str(user['username']), quote=False)}"
            if user.get("username")
            else "—"
        )
        safe_status = html.escape(str(user.get("status") or ""), quote=False)
        lines.append(
            f"{emoji} {safe_name} ({safe_username})\n"
            f"   ID: <code>{user['user_id']}</code> | "
            f"Статус: {safe_status}"
        )

    chunks = split_message("\n".join(lines), max_len=4096)
    await send_chunked_messages(
        lambda text, reply_markup=None: message.answer(text, parse_mode="HTML"),
        chunks,
    )


@router.message(Command("approve"))
async def cmd_approve(message: Message, state: FSMContext | None = None) -> None:
    """Approve user by ID: /approve <user_id>."""
    from bot.database.db import get_db

    await clear_active_naming_state(message.bot, state)

    parts = (message.text or message.caption or "").split()
    if len(parts) != 2:
        await message.answer("Использование: /approve &lt;user_id&gt;")
        return

    try:
        user_id = int(parts[1])
    except ValueError:
        await message.answer("❌ Некорректный ID пользователя.")
        return

    db = get_db()
    user = await db.get_user(user_id)
    if not user:
        await message.answer("❌ Пользователь не найден.")
        return

    await db.update_user_status(user_id, "approved")
    safe_name = html.escape(str(user.get("full_name") or ""), quote=False)
    await message.answer(f"✅ Пользователь {safe_name} одобрен.")

    try:
        await message.bot.send_message(
            chat_id=user_id,
            text="🎉 Ваш доступ одобрен! Можете отправлять файлы для расшифровки.",
        )
    except Exception:
        pass


@router.message(Command("revoke"))
async def cmd_revoke(message: Message, state: FSMContext | None = None) -> None:
    """Revoke user access: /revoke <user_id>."""
    from bot.database.db import get_db

    await clear_active_naming_state(message.bot, state)

    parts = (message.text or message.caption or "").split()
    if len(parts) != 2:
        await message.answer("Использование: /revoke &lt;user_id&gt;")
        return

    try:
        user_id = int(parts[1])
    except ValueError:
        await message.answer("❌ Некорректный ID пользователя.")
        return

    db = get_db()
    user = await db.get_user(user_id)
    if not user:
        await message.answer("❌ Пользователь не найден.")
        return

    await db.update_user_status(user_id, "rejected")
    safe_name = html.escape(str(user.get("full_name") or ""), quote=False)
    await message.answer(f"🚫 Доступ пользователя {safe_name} отозван.")


@router.message(Command("stats"))
async def cmd_stats(message: Message, state: FSMContext | None = None, **kwargs) -> None:
    """Show bot usage statistics."""
    from bot.database.db import get_db

    await clear_active_naming_state(message.bot, state)

    db = get_db()
    stats = await db.get_stats()
    
    config = kwargs.get("config") or load_config()
    balance = await db.get_balance(
        initial_balance=config.app.assemblyai_initial_balance,
        rate_per_hour=config.app.assemblyai_rate_per_hour,
    )
    
    or_balance_text = "Не настроен"
    if config.openrouter.api_key:
        from bot.services.formatter import format_openrouter_balance, get_openrouter_balance
        or_bal = await get_openrouter_balance(config.openrouter.api_key)
        or_balance_text = format_openrouter_balance(or_bal)

    await message.answer(
        "📊 <b>Статистика бота:</b>\n\n"
        f"👥 Пользователей: {stats['total_users']}\n"
        f"   ✅ Одобрено: {stats['approved_users']}\n"
        f"   ⏳ Ожидают: {stats['pending_users']}\n"
        f"   ❌ Отклонено: {stats['rejected_users']}\n\n"
        f"📝 Расшифровок аудио: {stats['total_transcriptions']}\n"
        f"⏱ Обработано аудио: {stats['total_duration_formatted']}\n"
        f"🎬 YouTube-роликов: {stats.get('youtube_transcriptions', 0)}\n\n"
        f"💰 <b>Баланс API:</b>\n"
        f"🎙 Звук (AssemblyAI): ${balance['remaining']:.2f} (~{balance['hours_remaining']:.0f}ч)\n"
        f"🤖 Текст (OpenRouter): {or_balance_text}",
        parse_mode="HTML",
    )
