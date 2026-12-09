# Code Research: `speaker-naming`

## 1. Entry Points

- **`bot/main.py`** — Bot bootstrap, polling loop, global `ParseMode.HTML`, router registration, and 180-day periodic cleanup.
  - `main() -> None` (`bot/main.py:42-102`): creates `Bot(..., default=DefaultBotProperties(parse_mode=ParseMode.HTML))` (`:77-81`), `dp = Dispatcher()` (implicit `MemoryStorage`, no FSM configured yet) (`:82`), stores `dp.workflow_data["config"] = config` (`:83`), registers routers in order: `start.router`, `admin.router`, `media.router` (`:86-89`).
  - `_periodic_raw_text_cleanup(db: Database, retention_days: int = 180, interval_seconds: float = 86400) -> None` (`bot/main.py:19-39`): runs on startup (`:63`) and every 24h in a background `asyncio.Task` (`:91`).

- **`bot/handlers/media.py`** — Media ingestion, transcription/formatting pipeline, message output, `.txt` export, and translation callback.
  - `_process_media(message: Message, input_path: str, file_name: str, file_type: str, file_size_bytes: int = 0, download_time: float = 0, **kwargs) -> None` (`bot/handlers/media.py:68-293`):
    - Builds `text_for_llm` from `result.utterances` (`:187-202`) and persists it via `db.save_raw_text(transcription_id, text_for_llm)` (`:205-206`).
    - Calls `format_with_llm(text_for_llm, result.language, duration, mode=llm_mode)` (`:221`).
    - Calls `format_transcription(...)` (`:227-231`) and `split_message(formatted)` (`:232`).
    - Sends chunks via `await message.answer(part, reply_markup=reply_markup)` (`:233-247`); `reply_markup` is attached **only** on the last chunk (`i == len(parts) - 1`) when `result.language != "ru"` (`:237-245`). Return values (`Message` / `message_id`) are currently discarded.
    - Exports `.txt` file via `message.answer_document(...)` when `len(formatted) > 4000` (`:250-262`).
  - `handle_translate_callback(callback: CallbackQuery) -> None` (`bot/handlers/media.py:403-446`): matched by `@router.callback_query(F.data.startswith("translate_"))`; reads `db.get_raw_text(transcription_id)`, calls `format_with_llm(dialogue_text, target_language="ru", mode=llm_mode)`, prepends `translated_header`, splits, and sends new messages (no `.txt` export).
  - Media routes (`:365-398`): `F.voice`, `F.video_note`, `F.video`, `F.audio`, `F.document` — none use `StateFilter`. No handler in any router currently matches plain `F.text`.

- **`bot/services/transcriber.py`** — AssemblyAI STT/diarization client, speaker emoji/label localization, output rendering, and message splitting.
  - `SPEAKER_COLORS` (`:19`): `["🔵", "🟢", "🔴", "🟡", "🟣", "🟤", "⚪", "🟠"]` (8 colors; `_speaker_emoji` wraps via `% 8` at `:80`).
  - `LOCALIZATIONS` (`:24-46`): only `"ru"` (`speaker_label: "Спикер"`) and `"en"` (`speaker_label: "Speaker"`). All other language codes (e.g., `"de"`, `"uk"`, `""`) fall back to `"en"` (`"Speaker"`).
  - `format_transcription(result: TranscriptionResult, file_name: str, duration_str: str, llm_text: str | None = None, llm_model: str | None = None) -> str` (`:252-298`): builds localized header + either `llm_text`, diarized `utterances` fallback (`f"{emoji} {loc['speaker_label']} {speaker_num} [{ts}]\n{u.text}\n"`), or plain `result.text`.
  - `split_message(text: str, max_len: int = 4096) -> list[str]` (`:301-317`): splits on `"\n"` boundaries up to `max_len`, hard-splitting at `max_len` if no newline exists.

- **`bot/services/formatter.py`** — OpenRouter LLM verbatim formatting and Russian translation.
  - `SYSTEM_PROMPT` (`:21-36`): instructs LLM to preserve speaker labels (`🔵 Спикер 1 / 🔵 Speaker 1`, `🟢 Спикер 2 / 🟢 Speaker 2`, etc.) and `[MM:SS]` timestamps verbatim, and write summary (`📌 Краткое содержание:` / `📌 Summary:`).
  - `format_with_llm(text: str, language: str = "", duration_seconds: float = 0.0, target_language: str | None = None, mode: str = "paid") -> FormattedResult` (`:310-351`): tries `FAST_PAID_MODELS` (in `paid` mode) then configured + discovered `:free` models within `LLM_TOTAL_TIMEOUT = 90.0`.
  - Length guards (`:149-161`): formatting rejects `len(result) < len(text)`; translation rejects `len(result) < len(text) * 0.5`.

- **`bot/handlers/start.py`** & **`bot/handlers/admin.py`** — Commands and access callbacks registered before `media.router`.
  - `start.router`: `/start`, `/llmode`, callbacks `request_access`, `approve_*`, `reject_*`.
  - `admin.router`: router-level `IsAdminFilter()` on `router.message`; handles `/users`, `/approve`, `/revoke`, `/stats`.

## 2. Data Layer

- **`bot/database/db.py`** — Singleton `Database` wrapping `aiosqlite` at `data/bot.db` (opens/closes a connection per method call; no explicit WAL mode or `PRAGMA foreign_keys`).
- **Tables**:
  - `users` (`:31-40`): `user_id` (PK), `username`, `full_name`, `status` (`pending` | `approved` | `rejected`), `llm_mode` (`paid` | `free`, default `'paid'`), `created_at`.
  - `transcriptions` (`:41-56`): `id` (PK AUTOINCREMENT), `user_id` (FK → `users.user_id`), `file_name`, `file_type`, `duration_seconds`, `language`, `speakers_count`, `status` (`processing` | `completed` | `failed`), `created_at`, `completed_at`, `raw_text`. Index: `idx_transcriptions_status` on `status`.
- **What is NOT stored today**:
  - `formatted_text` (final rendered or LLM-formatted text) is not persisted — only `raw_text` (`text_for_llm`).
  - Telegram `chat_id` / sent `message_id`s (text chunks or `.txt` document) are not persisted.
  - `llm_model` used for formatting is not persisted (only logged).
  - Structured `utterances` or `speaker_names` mapping are not persisted.
  - There is no `get_transcription(transcription_id)` method returning row metadata (`user_id`, `file_name`, `language`, `speakers_count`, `status`, `raw_text`); only `get_raw_text(transcription_id)` (`:182-189`) exists.
- **Migration pattern** (`:57-67`): idempotent inline `ALTER TABLE ... ADD COLUMN ...` wrapped in `try / except aiosqlite.OperationalError: pass` inside `Database.init()`.
- **Retention cleanup** (`:191-210`):
  - `cleanup_old_raw_texts(self, retention_days: int = 180) -> int` executes:
    `UPDATE transcriptions SET raw_text = NULL WHERE raw_text IS NOT NULL AND COALESCE(completed_at, created_at) < datetime('now', ?)`.
  - Preserves row metadata (`duration_seconds`, `status`) so `get_stats()` and `get_balance()` stay accurate.
  - Any new columns holding transcript text, speaker names (PII), or message references must also be cleared by this retention cleanup.

## 3. Similar Features

- **Inline button + callback backed by `transcriptions.id`**:
  - `translate_{transcription_id}` in `bot/handlers/media.py:237-245` and `handle_translate_callback` (`:403-446`): uses `InlineKeyboardBuilder` on the final output chunk, loads stored data from SQLite by `transcription_id`, and sends follow-up messages.
- **Admin approve/reject inline callbacks with in-place message edit**:
  - `on_approve_user` / `on_reject_user` in `bot/handlers/start.py:134-195`: uses `F.data.startswith(...)`, checks `callback.from_user.id`, calls `callback.answer(...)`, and edits the message via `callback.message.edit_text(...)`.
- **`.txt` temp-file export**:
  - `bot/handlers/media.py:250-262`: writes UTF-8 file to `TEMP_DIR / f"transcription_{transcription_id}.txt"`, sends via `FSInputFile(..., filename=f"{file_name}_расшифровка.txt")`, deletes in `finally` with `cleanup_temp_file`.

## 4. Integration Points

- **Speaker numbering & label construction** (currently duplicated in two places):
  - `bot/handlers/media.py:187-200` (`text_for_llm` generation): orders speakers by first appearance in `result.utterances` (`speaker_num = list(speaker_map.keys()).index(u.speaker) + 1`), formats `f"{emoji} {speaker_label} {speaker_num} [{ts}]\n{u.text}"`.
  - `bot/services/transcriber.py:286-294` (`format_transcription` fallback when `llm_text` is `None`): identical numbering and format.
  - `result.speakers_count` (`bot/services/transcriber.py:239,245`): `len({u.speaker for u in utterances})`. Stored via `db.complete_transcription(..., speakers_count=result.speakers_count)` (`media.py:177-181`).
- **Inline keyboard on final chunk** (`bot/handlers/media.py:233-247`):
  - Currently only builds keyboard if `i == len(parts) - 1 and result.language != "ru"`. For speaker naming (`result.speakers_count >= 2`), keyboard construction must combine buttons conditionally (translation button when `lang != "ru"`, speaker-naming button when `speakers_count >= 2`, or both).
- **Translation interaction** (`bot/handlers/media.py:403-446`):
  - `handle_translate_callback` reads `db.get_raw_text(transcription_id)` and passes it to `format_with_llm(dialogue_text, target_language="ru", mode=llm_mode)`.
- **Authorization** (`bot/services/auth.py:9-41`):
  - `is_user_authorized(message: Message, config=None) -> bool` is coupled to `Message` (calls `message.answer(...)`). No shared `CallbackQuery` authorization helper exists yet.
- **Router / FSM dispatch** (`bot/main.py:82-89`):
  - `start.router` → `admin.router` → `media.router`.
  - Because `start.router` and `admin.router` run first without `StateFilter`, commands (`/start`, `/llmode`, `/users`, `/stats`) will match ahead of any FSM state handler in `media.router`.
  - Media handlers (`F.voice`, `F.audio`, `F.video`, `F.video_note`, `F.document`) in `media.router` also have no `StateFilter`, so sending a new media file during an active FSM state would run `_process_media` unless handled explicitly.

## 5. Existing Tests

- **Framework & runner**: `pytest>=8.0.0`, `pytest-asyncio>=0.24.0` (`pyproject.toml`: `asyncio_mode = "auto"`, `testpaths = ["tests"]`, `pythonpath = ["."]`). Executed via `pytest -v` in `.github/workflows/ci.yml` on Python 3.11.
- **Test files & coverage**:
  - `tests/test_db.py`: real temp SQLite via `tmp_path` fixture (`db`); covers `Database.init()` legacy migration & idempotency, user lifecycle, transcription stats/balance, and `cleanup_old_raw_texts` cutoff bracketing (`-181` vs `-179` days).
  - `tests/test_transcriber.py`: `split_message`, `format_transcription` (RU/EN/fallback), and `transcribe_audio` with `httpx.Client` monkeypatched.
  - `tests/test_formatter.py`: `format_with_llm`, paid/free fallback chain, verbatim & 50% translation length guards, free-model discovery, OpenRouter balance.
  - `tests/test_media.py`: `handle_document` routing and `_periodic_raw_text_cleanup` loop using `SimpleNamespace` + `AsyncMock` + `monkeypatch`.
  - `tests/test_audio.py`, `tests/test_config.py`, `tests/test_backup.py`.

## 6. Shared Utilities

- `bot/services/transcriber.py`: `LOCALIZATIONS`, `SPEAKER_COLORS`, `_speaker_emoji`, `_format_timestamp`, `format_transcription`, `split_message`.
- `bot/services/audio.py`: `TEMP_DIR`, `cleanup_temp_file`, `format_duration`.
- `bot/database/db.py`: `get_db`.
- `bot/config.py`: `load_config`.

## 7. Potential Problems

- **HTML escaping & injection (`ParseMode.HTML`)**: `bot/main.py:80` sets `ParseMode.HTML` globally, but `html.escape()` is not used anywhere. User-supplied speaker names containing `<`, `>`, or `&` will raise `TelegramBadRequest` or inject HTML tags unless escaped for Telegram rendering (while keeping `.txt` export and DB storage unescaped).
- **Regex / substring replacement collisions**: Replacing `"Спикер 1"` without a trailing digit boundary `(?!\d)` corrupts `"Спикер 10"`, `"Спикер 11"`. `SPEAKER_COLORS` cycles every 8 speakers (`idx % 8`). Storing canonical base text + a separate `speaker_names` mapping allows safe, non-destructive re-renaming.
- **LLM label drift & summary references**: LLMs may refer to speakers inside the summary without emoji/timestamp (including Russian inflected forms like `Спикера 1`, `Спикеру 2`). For `translate_{id}`, applying saved speaker names to `raw_text` before calling OpenRouter lets the LLM translate and summarize using the real names naturally.
- **Missing authorization & ownership checks on callbacks**: `handle_translate_callback` currently skips user authorization and ownership checks; new speaker-naming callbacks must verify the user is still approved/admin and owns the transcription (or is admin).
- **Telegram message edit limits & multi-chunk overflow**: Replacing `"Спикер 1"` with a longer name across many utterances can push a chunk past 4096 chars or change chunk count; edits also fail on old/deleted messages and cannot attach/replace `.txt` documents.
- **Stale / lost FSM state on container restart**: `Dispatcher()` uses in-memory `MemoryStorage`; container restarts clear active FSM state.
- **180-day retention gap if new columns aren't wired into cleanup**: `cleanup_old_raw_texts(180)` only clears `raw_text`; any new `formatted_text` / `speaker_names` columns must also be cleared by the same 180-day cleanup.

## 8. Constraints & Infrastructure

- Python 3.11 (`python:3.11-slim`), `aiogram>=3.4.0`, `aiosqlite>=0.19.0`, `httpx[http2]>=0.27.0`, no Redis/external state backend, single container `voicetotext-bot`, persistent `./data:/app/data`, 180-day cleanup on startup + every 24h.
