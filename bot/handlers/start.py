"""Start command handler — greeting and access request."""

import html

from aiogram import Router, F
from aiogram.filters import CommandStart, Command
from aiogram.fsm.context import FSMContext
from aiogram.types import Message, CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton
from bot.config import load_config
from bot.handlers.media import clear_active_naming_state

router = Router(name="start")


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext | None = None, **kwargs) -> None:
    """Handle /start command — show greeting and access request button."""
    from bot.database.db import get_db

    if message.from_user is None:
        return

    await clear_active_naming_state(message.bot, state)
    
    config = kwargs.get("config") or load_config()
    db = get_db()
    user = await db.get_user(message.from_user.id)

    if message.from_user.id == config.bot.admin_id:
        # Admin is always authorized
        if not user:
            await db.add_user(
                user_id=message.from_user.id,
                username=message.from_user.username,
                full_name=message.from_user.full_name,
                status="approved",
            )
        await message.answer(
            "👋 Привет, админ!\n\n"
            "Бот готов к работе. Отправь мне аудио/видео файл или ссылку на YouTube, "
            "и я подготовлю расшифровку или саммари субтитров.\n\n"
            "📋 Команды:\n"
            "/users — список пользователей\n"
            "/stats — статистика\n"
        )
        return

    if user and user["status"] == "approved":
        await message.answer(
            "👋 С возвращением!\n\n"
            "Отправь мне аудио/видео файл или ссылку на YouTube, "
            "и я подготовлю расшифровку или саммари субтитров.\n\n"
            "🎤 Поддерживаю: голосовые, видеосообщения, "
            "MP3, WAV, OGG, MP4, ссылки YouTube и другие форматы."
        )
    elif user and user["status"] == "pending":
        await message.answer(
            "⏳ Ваш запрос на доступ ожидает одобрения администратором.\n"
            "Пожалуйста, подождите."
        )
    elif user and user["status"] == "rejected":
        await message.answer(
            "❌ Ваш запрос на доступ был отклонён.\n"
            "Свяжитесь с администратором для получения доступа."
        )
    else:
        keyboard = InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(
                text="🔑 Запросить доступ",
                callback_data="request_access",
            )]
        ])
        await message.answer(
            "👋 Привет! Я бот для расшифровки аудио и видео в текст.\n\n"
            "🎤 Умею распознавать речь и разделять по спикерам.\n"
            "📝 Возвращаю красиво отформатированный текст.\n\n"
            "Для начала работы нажмите кнопку ниже, "
            "чтобы запросить доступ.",
            reply_markup=keyboard,
        )


@router.callback_query(F.data == "request_access")
async def on_request_access(callback: CallbackQuery, **kwargs) -> None:
    """Handle access request button press."""
    from bot.database.db import get_db

    if callback.from_user is None:
        return

    config = kwargs.get("config") or load_config()
    db = get_db()
    user = await db.get_user(callback.from_user.id)

    if user:
        if user["status"] == "pending":
            await callback.answer("⏳ Вы уже отправили запрос. Ожидайте одобрения.", show_alert=True)
            return
        elif user["status"] == "approved":
            await callback.answer("✅ У вас уже есть доступ.", show_alert=True)
            return
        elif user["status"] == "rejected":
            await callback.answer("❌ Ваш запрос на доступ был отклонён.", show_alert=True)
            return
    else:
        # New user — add to database
        await db.add_user(
            user_id=callback.from_user.id,
            username=callback.from_user.username,
            full_name=callback.from_user.full_name,
            status="pending",
        )

    # Notify admin
    admin_keyboard = InlineKeyboardMarkup(inline_keyboard=[
        [
            InlineKeyboardButton(
                text="✅ Одобрить",
                callback_data=f"approve_{callback.from_user.id}",
            ),
            InlineKeyboardButton(
                text="❌ Отклонить",
                callback_data=f"reject_{callback.from_user.id}",
            ),
        ]
    ])

    safe_name = html.escape(callback.from_user.full_name or "", quote=False)
    username_str = (
        f"@{html.escape(callback.from_user.username, quote=False)}"
        if callback.from_user.username
        else "нет"
    )
    await callback.bot.send_message(
        chat_id=config.bot.admin_id,
        text=(
            "🔔 Новый запрос на доступ!\n\n"
            f"👤 Имя: {safe_name}\n"
            f"📛 Username: {username_str}\n"
            f"🆔 ID: {callback.from_user.id}"
        ),
        reply_markup=admin_keyboard,
    )

    await callback.answer()
    await callback.message.edit_text(
        "✅ Запрос на доступ отправлен!\n"
        "Ожидайте одобрения администратором."
    )


@router.callback_query(F.data.startswith("approve_"))
async def on_approve_user(callback: CallbackQuery, **kwargs) -> None:
    """Admin approves user access."""
    from bot.database.db import get_db

    if callback.from_user is None:
        return

    config = kwargs.get("config") or load_config()
    if callback.from_user.id != config.bot.admin_id:
        await callback.answer("Только админ может это делать.", show_alert=True)
        return

    user_id = int(callback.data.split("_")[1])
    db = get_db()
    await db.update_user_status(user_id, "approved")

    await callback.answer("Пользователь одобрен!")
    base_text = html.escape(getattr(callback.message, "text", None) or "", quote=False)
    await callback.message.edit_text(
        base_text + "\n\n✅ Доступ одобрен."
    )

    # Notify user
    try:
        await callback.bot.send_message(
            chat_id=user_id,
            text=(
                "🎉 Ваш доступ одобрен!\n\n"
                "Теперь вы можете отправлять мне аудио и видео файлы "
                "для расшифровки в текст.\n\n"
                "🎤 Поддерживаю: голосовые, видеосообщения, "
                "MP3, WAV, OGG, MP4 и другие форматы."
            ),
        )
    except Exception:
        pass  # User may have blocked the bot


@router.callback_query(F.data.startswith("reject_"))
async def on_reject_user(callback: CallbackQuery, **kwargs) -> None:
    """Admin rejects user access."""
    from bot.database.db import get_db

    if callback.from_user is None:
        return

    config = kwargs.get("config") or load_config()
    if callback.from_user.id != config.bot.admin_id:
        await callback.answer("Только админ может это делать.", show_alert=True)
        return

    user_id = int(callback.data.split("_")[1])
    db = get_db()
    await db.update_user_status(user_id, "rejected")

    await callback.answer("Пользователь отклонён.")
    base_text = html.escape(getattr(callback.message, "text", None) or "", quote=False)
    await callback.message.edit_text(
        base_text + "\n\n❌ Доступ отклонён."
    )

    # Notify user
    try:
        await callback.bot.send_message(
            chat_id=user_id,
            text="❌ К сожалению, ваш запрос на доступ был отклонён.",
        )
    except Exception:
        pass


@router.message(Command("llmode"))
async def cmd_llmode(message: Message, state: FSMContext | None = None, **kwargs) -> None:
    """Toggle LLM mode between free and paid."""
    from bot.database.db import get_db

    if message.from_user is None:
        return

    await clear_active_naming_state(message.bot, state)
    
    config = kwargs.get("config") or load_config()
    db = get_db()
    
    user = await db.get_user(message.from_user.id)
    if not user and message.from_user.id != config.bot.admin_id:
        await message.answer("❌ У вас нет доступа к этой команде.")
        return
        
    if user and user["status"] != "approved" and message.from_user.id != config.bot.admin_id:
        await message.answer("❌ У вас нет доступа к этой команде.")
        return

    parts = (message.text or message.caption or "").split()
    if len(parts) == 2 and parts[1].lower() in ("free", "paid"):
        new_mode = parts[1].lower()
        if user:
            await db.update_user_llm_mode(message.from_user.id, new_mode)
        else:
            # Admin who is not in DB yet
            await db.add_user(
                user_id=message.from_user.id,
                username=message.from_user.username,
                full_name=message.from_user.full_name,
                status="approved",
                llm_mode=new_mode
            )
        mode_str = "💸 Платный (быстрые нейросети)" if new_mode == "paid" else "🆓 Бесплатный (перебор моделей)"
        await message.answer(f"✅ Режим форматирования изменён на:\n**{mode_str}**", parse_mode="Markdown")
    else:
        current_mode = user.get("llm_mode", "paid") if user else "paid"
        mode_str = "💸 Платный" if current_mode == "paid" else "🆓 Бесплатный"
        await message.answer(
            f"Текущий режим форматирования: **{mode_str}**\n\n"
            "Используйте команду для переключения:\n"
            "`/llmode paid` — быстрые качественные платные модели (GPT-4o-mini, Claude)\n"
            "`/llmode free` — бесплатные модели (может занимать больше времени)",
            parse_mode="Markdown"
        )
