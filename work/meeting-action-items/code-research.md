# Code Research: meeting-action-items

## 1. Entry Points

- **`bot/handlers/media.py`** — Handles all media intake, transcription delivery, speaker-naming FSM/callbacks, and on-demand Russian translation callback.
  - `build_transcription_keyboard(transcription_id: int, language: str | None, speakers_count: int, *, has_custom_names: bool = False) -> InlineKeyboardMarkup | None` (L87–117): Builds the inline keyboard attached to the final message chunk. Currently adds `rename_start:{id}` if `speakers_count >= 2` and `translate_{id}` if `language != "ru"`; returns `None` when no buttons apply (e.g., Russian single-speaker recording).
  - `_process_media(message: Message, input_path: str, file_name: str, file_type: str, file_size_bytes: int = 0, download_time: float = 0, **kwargs) -> None` (L155–376): Runs audio extraction, AssemblyAI STT, `db.save_raw_text` (L293), OpenRouter verbatim formatting (`format_with_llm`, L308), `format_transcription` (plain text, L314–318), `db.save_formatted_text` (L319), chunked delivery with `build_transcription_keyboard(..., has_custom_names=False)` on the final chunk only (L322–330), and `.txt` export if `len(formatted) > 4000` (L333–345).
    - **Вариант Б integration point:** When `result.speakers_count >= 2` and `text_for_llm` has `> 10` chars, speaker-name auto-detection can run in parallel with `format_with_llm` (e.g., `asyncio.gather`) inside the existing heartbeat block so wall-clock latency does not increase. Canonical `formatted` (with `Спикер N`) MUST still be saved to `db.save_formatted_text` before substitution so subsequent `🏷 Изменить имена` flows work; validated detected names (`1..speakers_count`, passing `validate_speaker_name`) are persisted with source `"ai"`, substituted via `apply_speaker_names` (escaped via `html.escape(..., quote=False)` for Telegram chunks, raw for `.txt`), and toggle `has_custom_names=True`. Failures/timeouts degrade silently to publishing with `Спикер N` and `has_custom_names=False`.
  - `_finalize_speaker_naming(bot: Bot, chat_id: int, snapshot: dict) -> None` (L579–644): Saves `speaker_names` (L603), renders updated transcript (`apply_speaker_names` + `html.escape(..., quote=False)`, L605–606), and re-delivers chunked messages with `build_transcription_keyboard(..., has_custom_names=bool(draft_names))` on the final chunk only (L609–619) plus `.txt` export if `len(plain_updated) > 4000` (L621–634).
    - **Source tracking integration:** When saving `draft_names`, speakers explicitly entered in the FSM dialog (including re-entering the same name to confirm an `"ai"` name) should be recorded with source `"manual"`, while skipped speakers (`⏭ Пропустить`) that retained a prior `"ai"` or `"manual"` name preserve their existing source. If `draft_names == initial_names` but sources changed (`"ai"` → `"manual"`), `_finalize_speaker_naming` must still persist updated sources and reply `"Имена подтверждены."` without re-sending the unchanged transcript.
  - `handle_translate_callback(callback: CallbackQuery, **kwargs) -> None` (`@router.callback_query(F.data.startswith("translate_"))`, L882–964): On-demand LLM callback for Russian translation; serves as the primary pattern for a new action-items callback handler on the same `router`.
  - `handle_rename_start(callback: CallbackQuery, state: FSMContext, **kwargs) -> None` (`@router.callback_query(F.data.startswith("rename_start:"))`, L646–715): Starts/restarts speaker-naming FSM; uses `:`-delimited `callback_data` and calls `clear_active_naming_state`.

- **`bot/services/formatter.py`** — OpenRouter LLM client for verbatim formatting, summary generation, Russian translation, model discovery, and credits check.
  - `format_with_llm(text: str, language: str = "", duration_seconds: float = 0.0, target_language: str | None = None, mode: str = "paid") -> FormattedResult` (L310–350): Public async entrypoint wrapping the model fallback chain under `LLM_TOTAL_TIMEOUT` (90s).
  - `_sync_call_openrouter(api_key: str, model: str, text: str, language: str, duration_seconds: float, target_language: str | None = None) -> str` (L54–165): Synchronous `httpx.Client(http2=True)` POST to `/chat/completions` run in `asyncio.to_thread`.
  - `_get_models(mode: str = "paid") -> list[str]` (L241–274): Resolves ordered model fallback chain for `paid` or `free` mode.

- **`bot/main.py`** — Bot bootstrap, global `ParseMode.HTML`, DB init, retention cleanup loop, and router registration (`start.router` → `admin.router` → `media.router`, L86–89).
  - `main() -> None` (L42–102): Sets `DefaultBotProperties(parse_mode=ParseMode.HTML)` globally on `Bot` (L80) and injects `dp.workflow_data["config"] = config` (L83).

## 2. Data Layer

- **`bot/database/db.py`** — Async SQLite wrapper singleton (`get_db() -> Database`), stored at `data/bot.db`. Schema evolves via idempotent `ALTER TABLE` statements in `Database.init()` (L60–70).
  - **`transcriptions` table** (L42–59):
    - `id INTEGER PRIMARY KEY AUTOINCREMENT`
    - `user_id INTEGER NOT NULL` (FK → `users.user_id`)
    - `file_name TEXT`, `file_type TEXT`, `duration_seconds REAL`
    - `language TEXT` (AssemblyAI ISO code, e.g., `"ru"`, `"en"`, `"de"`, or `""`/NULL)
    - `speakers_count INTEGER`
    - `status TEXT NOT NULL DEFAULT 'pending'` (`'processing'` | `'completed'` | `'failed'`)
    - `created_at TIMESTAMP`, `completed_at TIMESTAMP`
    - `raw_text TEXT`: Speaker-labeled utterances (`🔵 Спикер 1 [00:00]\n<text>`) or plain `result.text` (when no utterances). Saved before LLM formatting (`media.py:293`). Does not include transcription metadata header or base summary.
    - `formatted_text TEXT`: Canonical rendered message (header + summary + formatted/raw body) prior to speaker substitution. Saved before buttons are sent (`media.py:319`). May be `NULL` on legacy pre-speaker-naming rows where `raw_text` is populated.
    - `speaker_names TEXT`: JSON object mapping 1-based speaker number string to raw display name (e.g., `{"1": "Иван <PM>"}`), or `NULL`.
  - **`users` table** (L32–41): Stores `user_id`, `username`, `full_name`, `status` (`pending`|`approved`|`rejected`), `llm_mode` (`paid`|`free`, default `'paid'`), `created_at`.
  - Key methods:
    - `get_transcription(self, transcription_id: int) -> Optional[dict]` (L216–242): Returns full row dict with `speaker_names` safely decoded from JSON into `dict[str, str]` (empty dict on `NULL` or malformed JSON).
    - `get_user(self, user_id: int) -> Optional[dict]` (L95–103): Used to read `llm_mode` (`user.get("llm_mode", "paid") if user else "paid"`). Note: `ADMIN_ID` may be absent from `users` table if they never ran `/start` or `/llmode`.
    - `cleanup_old_raw_texts(self, retention_days: int = 180) -> int` (L244–263): Nulls `raw_text`, `formatted_text`, and `speaker_names` where `COALESCE(completed_at, created_at) < datetime('now', '-180 days')`, keeping rows intact for `get_stats()` and `get_balance()`. Runs on startup (`bot/main.py:63`) and every 24h (`_periodic_raw_text_cleanup`).
  - **Schema change / caching assessment:**
    - Action-item extraction results stay on demand without DB caching (matching `translate_{id}`), so repeated clicks after renaming always return fresh results and no new result text column is needed.
    - Distinguishing AI-detected names from manually entered names (to enforce manual priority and show mismatch warnings specifically against manual names) requires one lightweight additive column: `speaker_names_sources TEXT` (JSON map `{"1": "manual", "2": "ai"}`) added via the existing idempotent `ALTER TABLE` loop in `Database.init()` (L60–70).
    - **Backwards compatibility:** Existing rows where `speaker_names` is non-empty and `speaker_names_sources` is `NULL` default every saved speaker key to `"manual"` in `get_transcription()`, preventing AI from overwriting previously manually entered names.
    - **Retention:** `cleanup_old_raw_texts(180)` (L244–263) must also NULL `speaker_names_sources` alongside `raw_text`, `formatted_text`, and `speaker_names`.

## 3. Similar Features

- **On-demand Russian translation (`bot/handlers/media.py:882–964`, `handle_translate_callback`)**:
  - **Callback data parsing:** `_parse_int_field(callback.data.split("_"), 1)`; invalid ID returns `callback.answer("❌ Некорректный идентификатор расшифровки.", show_alert=True)`.
  - **Authorization & ownership:** Checks `is_user_id_authorized(callback.from_user.id, config)` first, then fetches `record = await db.get_transcription(transcription_id)` and checks `_can_access_transcription(record, callback.from_user.id, config.bot.admin_id)`. Both deny with `callback.answer("❌ У вас нет доступа.", show_alert=True)`.
  - **`InaccessibleMessage` (>48h) safety:** Uses `_resolve_callback_chat_id(callback)` and sends all replies via `callback.bot.send_message(chat_id=chat_id, ...)` instead of `callback.message.answer(...)`.
  - **Expired / missing text check (no status flicker):** Checks `dialogue_text = record.get("raw_text") if record else None` *before* sending the temporary status message; if missing, calls `await callback.answer()` and sends `"⏳ Текст этой расшифровки уже удалён по сроку хранения (180 дней) либо недоступен."`.
  - **Status message lifecycle:** Calls `await callback.answer("⏳ ...")`, sends temporary `status_msg`, tracks `status_deleted = False`. On LLM error, edits `status_msg` with escaped error. On success, deletes `status_msg` and sets `status_deleted = True` before sending chunks. In `except Exception`, edits `status_msg` only if `not status_deleted`, otherwise sends a new error message.
  - **Speaker name substitution:** Reads `speaker_names = record.get("speaker_names") or {}` and applies `apply_speaker_names(dialogue_text, speaker_names, escape_html=False)` before sending to OpenRouter.
  - **HTML escaping & chunking:** Escapes LLM output with `html.escape(text, quote=False)`, prepends static HTML header (`<b>...</b>`), splits with `split_message(...)`, and sends chunks sequentially. Does **not** export `.txt` (unlike `_process_media` and `_finalize_speaker_naming`).

- **Speaker naming (`bot/handlers/media.py:58–84, 529–878`)**:
  - Uses `:`-separated `callback_data` (`rename_start:{id}`, `rename_skip:{id}:{step}`, `rename_cancel:{id}`).
  - Uses `clear_active_naming_state(bot, state)` to atomically clear `SpeakerNamingStates.waiting_for_name` and remove the prompt's inline keyboard before network awaits. Called by all command handlers (`start.py`, `admin.py`), media handlers (`_handle_media_item`), and `handle_rename_start`.
  - Exports `.txt` via `FSInputFile` + `bot.send_document` when unescaped text exceeds 4000 chars, deleting the temp file in `finally` (`media.py:621–634`).

## 4. Integration Points

- **Inline keyboard (`bot/handlers/media.py:87–117`)**:
  - `build_transcription_keyboard` is invoked in `_process_media` (L322) and `_finalize_speaker_naming` (L609). Adding `📋 Решения и задачи` here automatically places the button on both initial and post-rename transcriptions (final chunk only).
  - Keyboard row layout: each button currently uses `builder.row(...)` (one button per row).
- **Callback router (`bot/handlers/media.py`)**:
  - New `@router.callback_query(F.data.startswith(...))` handler registers on `media.router` (included last in `bot/main.py:89`). Callback queries do not conflict with message filters on `start`/`admin`.
  - If declared with `state: FSMContext | None = None`, `aiogram` injects the user's FSM context so the handler can decide whether to clear or preserve an active `SpeakerNamingStates.waiting_for_name` dialog.
- **Speaker-name substitution (`bot/services/transcriber.py:396–426`)**:
  - `apply_speaker_names(text, speaker_names, escape_html=False)` deterministically replaces `Спикер N` / `Speaker N` in `raw_text` (or `formatted_text`) in a single regex pass with trailing `(?!\d)` boundary, preserving emojis and `[MM:SS]` timestamps.
- **Language metadata (`bot/services/transcriber.py:26–48, 330–353`)**:
  - `record.get("language")` stores AssemblyAI's detected ISO code (`"ru"`, `"en"`, `"uk"`, `"de"`, etc., or `""`/`None`).
  - `LOCALIZATIONS` only defines `"ru"` and `"en"` (falling back to `"en"`).
  - `LANGUAGE_MAP` / `_get_language_name(code)` maps 15 ISO codes to native language names (`"ru"` → `"Русский"`, `"en"` → `"English"`, `"de"` → `"Deutsch"`, etc.), falling back to the raw code or `"Не определён"`. Passing the detected language (ISO code and/or native name) to the LLM prompt lets the model output sections and headings in the recording's original language even beyond RU/EN.
- **OpenRouter model chain (`bot/services/formatter.py:169–274, 308`)**:
  - `FAST_PAID_MODELS = ["openai/gpt-4o-mini", "anthropic/claude-3-haiku"]`
  - `_get_models(mode)` merges `FAST_PAID_MODELS` (when `mode == "paid"`) + `config.openrouter.models` (`OPENROUTER_MODELS` env or `DEFAULT_MODELS`) + cached `_sync_discover_free_models()` (`:free` models with `context_length >= 16000`, sorted largest context first).
  - Per-model timeout: `httpx.Timeout(timeout=60.0, connect=15.0, read=60.0, write=30.0)`; chain timeout: `LLM_TOTAL_TIMEOUT = 90.0`.
  - Prompt structure: system instructions + user content merged into a single `{"role": "user", "content": ...}` message because some `:free` models (e.g., `gemma-3-12b`) reject the `system` role (`formatter.py:103–111`).

## 5. Existing Tests

- **Runner & config:** `pytest>=8.0.0`, `pytest-asyncio>=0.24.0`; `pyproject.toml` sets `asyncio_mode = "auto"`, `asyncio_default_fixture_loop_scope = "function"`, `testpaths = ["tests"]`, `pythonpath = ["."]`. Executed via `pytest -v` in CI.
- **`tests/test_formatter.py`** (236 lines): Tests `format_with_llm`, `_get_models`, and `get_openrouter_balance` by monkeypatching `httpx.Client.post`, `httpx.Client.get`, and `httpx.AsyncClient.get` with `SimpleNamespace` fake responses. Uses an `autouse` fixture (`reset_formatter_env`) that resets `formatter._cached_free_models = []` and sets test env vars.
  - Representative signatures:
    - `async def test_paid_mode_falls_back_to_free_model_and_rejects_truncated_output(monkeypatch)` (L41)
    - `async def test_format_with_llm_returns_raw_text_on_total_timeout(monkeypatch)` (L158)
- **`tests/test_speaker_naming.py`** (696 lines): Tests `build_transcription_keyboard`, `_process_media` persistence ordering, full speaker-naming FSM flow, `InaccessibleMessage` >48h callbacks, concurrent double-taps (`asyncio.gather`), real `Dispatcher` + `MemoryStorage` offline routing (monkeypatching `bot.session.make_request`), auth/ownership checks, and `handle_translate_callback` (including saved speaker names, expired rows, and post-delete send failure). Uses a `test_db` fixture backed by a real temp SQLite file and patches `get_db` in `bot.database.db`, `bot.services.auth`, and `bot.handlers.media`.
  - Representative signatures:
    - `def test_build_transcription_keyboard_respects_speakers_count_and_language()` (L147)
    - `async def test_authorization_admin_access_and_translation_with_saved_names(test_db, monkeypatch)` (L613)
  - **Existing test impact:** Three tests in `tests/test_speaker_naming.py` assert exact button lists from `build_transcription_keyboard` (L148–162, L225–228, L294–297) and will need updating when a new button is added to that keyboard.
- **`tests/test_media.py`** (107 lines): Tests document media-type resolution, unsupported extension rejection, and `_periodic_raw_text_cleanup` error resilience/cancellation.
- **`tests/test_db.py`** (208 lines): Real temp SQLite tests for idempotent init/migration, user lifecycle/llm_mode, stats/balance, and 180-day `cleanup_old_raw_texts` boundary behavior.
- **`tests/test_transcriber.py`** (267 lines): Tests `split_message` (including HTML entity boundary safety), `format_transcription`, AssemblyAI upload/poll/timeout, `apply_speaker_names`, `extract_speaker_snippet`, and `validate_speaker_name`.
- **Coverage gaps relevant to this feature:** No tests exist yet for action-item extraction prompts/validation, duplicate-click concurrency locking on LLM callbacks, or `clear_active_naming_state` behavior on non-rename transcription buttons.

## 6. Shared Utilities

- **`bot/services/transcriber.py`**:
  - `apply_speaker_names(text: str, speaker_names: dict[str, str] | None, *, escape_html: bool = False) -> str` (L396–426): Single-pass regex speaker substitution.
  - `split_message(text: str, max_len: int = 4096) -> list[str]` (L303–327): Newline-aware chunking that avoids splitting inside HTML entities (`&amp;`, `&lt;`, etc.).
  - `LOCALIZATIONS` (L26–48), `LANGUAGE_MAP` (L330–346), `_get_language_name(code: str) -> str` (L349–353): Language mapping utilities.
- **`bot/handlers/media.py`**:
  - `_parse_int_field(parts: list[str], index: int) -> int | None` (L489–493)
  - `_can_access_transcription(record: dict, user_id: int, admin_id: int) -> bool` (L496–497)
  - `_resolve_callback_chat_id(callback: CallbackQuery) -> int` (L500–506)
  - `clear_active_naming_state(bot: Bot | None, state: FSMContext | None) -> bool` (L58–84)
  - `build_transcription_keyboard(...)` (L87–117)
- **`bot/services/auth.py`**:
  - `is_user_id_authorized(user_id: int, config=None) -> bool` (L9–19): Checks `ADMIN_ID` or `users.status == 'approved'`.
- **`bot/services/formatter.py`**:
  - `FormattedResult` dataclass (`formatted_text`, `model_used`, `error`) (L47–51)
  - `_get_models(mode: str = "paid") -> list[str]` (L241–274)
  - `OPENROUTER_BASE`, `FAST_PAID_MODELS`, `LLM_TOTAL_TIMEOUT`
- **`bot/services/audio.py`**:
  - `TEMP_DIR`, `cleanup_temp_file(file_path: str) -> None` (L17–18, L132–139): Relevant only if `.txt` export is added for long extraction outputs.

## 7. Potential Problems

- **Verbatim length guard incompatibility (`bot/services/formatter.py:149–161`):** `_sync_call_openrouter` raises `RuntimeError` if `len(result) < len(text)` (normal mode) or `len(result) < len(text) * 0.5` (translation mode). Action-item extraction compresses a full transcript (potentially tens of thousands of characters) into a brief bulleted list or a short "nothing found" message. Sharing `_sync_call_openrouter` without bypassing/replacing this guard will reject every valid response and exhaust the fallback chain.
- **`max_tokens: 16000` in `_sync_call_openrouter` (`formatter.py:113`):** Some `:free` models enforce lower completion token caps (e.g., 4K–8K) and reject requests with `max_tokens: 16000`. Action-item extraction output is concise and can use a smaller `max_tokens` (e.g., 2048–4096).
- **No duplicate-click concurrency guard on LLM callbacks (`media.py:882–964`):** `handle_translate_callback` has no in-flight lock. Rapid double-taps trigger concurrent OpenRouter requests (up to 90s each), double API cost, and duplicate chat messages. An in-memory in-flight set keyed by `(user_id, transcription_id)` (checked/inserted before any Telegram await after sync validation, removed in `finally`) prevents duplicate runs in this single-process bot.
- **No 30s heartbeat on callback LLM calls:** `_process_media` runs a 30s heartbeat task during OpenRouter formatting (`media.py:303–311`), whereas `handle_translate_callback` posts one static status message for up to `LLM_TOTAL_TIMEOUT` (90s). In `free` mode, users may wait 30–90s with no intermediate update unless a heartbeat or status update is used.
- **Active speaker-naming FSM interaction:** `handle_translate_callback` does not accept `state: FSMContext` or call `clear_active_naming_state`. Clicking an action-items button while `SpeakerNamingStates.waiting_for_name` is active would either leave the naming dialog open (so the user's next message is captured as a speaker name) or interrupt it if `clear_active_naming_state` is called — this behavior must be decided explicitly.
- **HTML parsing failures under global `ParseMode.HTML` (`bot/main.py:80`):** Unescaped `<`, `>`, `&` in LLM output (e.g., from speaker names like `Иван <PM>`, comparisons like `x < 5`, or upstream error strings in `resp.text[:200]`) cause Telegram `TelegramBadRequest` errors. Also, LLMs often emit Markdown (`**bold**`, `### Heading`) unless instructed otherwise; escaping LLM text with `html.escape(..., quote=False)` (matching `handle_translate_callback:943`) prevents parse failures.
- **Prompt injection via transcript & speaker names:** Because system instructions and transcript are merged into one `user` message (for free-model compatibility), adversarial text spoken in a recording or entered in `speaker_names` can attempt to override extraction instructions. Wrapping the transcript in explicit boundary markers and instructing the model to treat it strictly as source data mitigates this.
- **Source text selection (`raw_text` vs `formatted_text`) & short texts:**
  - `raw_text` is clean speaker-labeled dialogue without the header/base-summary overhead (and is always populated before formatting); falling back to `record.get("raw_text") or record.get("formatted_text")` handles any edge row with missing `raw_text`.
  - Very short transcripts (`len(text.strip()) < 10`) are skipped by `format_with_llm` (`formatter.py:329`); the extraction flow should handle very short transcripts explicitly (either returning the "nothing found" note directly or still running/handling gracefully without returning raw transcript text).
- **Missing `OPENROUTER_API_KEY`:** If unconfigured, the extraction service must return a clear error rather than falling back to returning raw transcript text (unlike verbatim formatting, raw text is not a valid fallback for action items).
- **Multi-language output beyond RU/EN:** `LOCALIZATIONS` only contains `"ru"` and `"en"`. For a recording in e.g. German or Ukrainian (`language="de"` / `"uk"`), static hardcoded RU/EN headers in Python would mismatch the detected language unless either the LLM generates localized section headers in the original language or headers are mapped appropriately.
- **Long transcripts (>16K tokens):** `MAX_AUDIO_DURATION` is 2 hours (7200s), which can produce transcripts exceeding the 16K context floor of discovered `:free` models (`formatter.py:228`), causing smaller models in the chain to fail with HTTP 400 and fall through (or hit the 90s total timeout).
- **Telegram callback answer deadline:** `callback.answer(...)` must be invoked promptly (Telegram expires unanswered callbacks after ~10s), before awaiting OpenRouter.

## 8. Constraints & Infrastructure

- **Runtime & dependencies (`Dockerfile`, `requirements.txt`):** Python 3.11 (`python:3.11-slim`), `aiogram>=3.4.0`, `aiohttp>=3.9.0`, `aiosqlite>=0.19.0`, `python-dotenv>=1.0.0`, `httpx[http2]>=0.27.0`. No new packages needed.
- **Deployment (`docker-compose.yml`):** Single container (`voicetotext-bot`, `restart: unless-stopped`, non-root `appuser`, read-only `bot/`, writable `./data:/app/data`, `TZ=Europe/Moscow`). Single-process long polling means in-memory guards (`MemoryStorage` FSM, in-flight sets) are consistent across all updates.
- **CI (`.github/workflows/ci.yml`):** GitHub Actions runs `pytest -v` on Python 3.11 on push/PR to `dev` and `main` (`contents: read`, 10-min timeout). No pre-commit hooks or linters configured.
- **Environment variables (`bot/config.py`, `.env.example`):** `BOT_TOKEN`, `ADMIN_ID`, `ASSEMBLYAI_API_KEY`, `OPENROUTER_API_KEY`, `OPENROUTER_MODELS`, `MAX_AUDIO_DURATION` (7200), `MAX_FILE_SIZE` (20971520), `LOG_LEVEL`, `ASSEMBLYAI_INITIAL_BALANCE`, `ASSEMBLYAI_RATE_PER_HOUR`. No new env variables required.
- **Telegram API constraints:**
  - `callback_data` max 64 bytes (e.g., `action_items:{id}` is well within limit).
  - Message text max 4096 chars (`split_message`).
  - Messages older than 48h arrive as `InaccessibleMessage` in callbacks (must use `bot.send_message(chat_id=...)`).
  - Global `ParseMode.HTML` requires escaping untrusted text.

## 9. External Libraries

- **OpenRouter API v1 (`/api/v1/chat/completions`, `/api/v1/models`)** — Already integrated via synchronous `httpx.Client(http2=True)` inside `asyncio.to_thread` (`bot/services/formatter.py`).
  - Endpoint: `POST https://openrouter.ai/api/v1/chat/completions` with `authorization: Bearer <key>`, `content-type: application/json`, `x-title: VoiceToText Bot`.
  - Payload contract for free+paid model compatibility: single `user` message (`messages: [{"role": "user", "content": ...}]`), low `temperature` (0.1–0.2), bounded `max_tokens`.
  - Error contract: non-200 HTTP status, JSON `"error"` key inside HTTP 200 body, or empty `"choices"` list — all handled in `_sync_call_openrouter` (`formatter.py:129–141`).
- **`aiogram` 3.x** — `InlineKeyboardBuilder`, `CallbackQuery`, `FSMContext`, `InaccessibleMessage`, `FSInputFile`. Already used across `bot/handlers/media.py`.
