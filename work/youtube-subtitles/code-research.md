# Code Research: `youtube-subtitles`

## 1. Entry Points

- **`bot/main.py`** — Application entrypoint: loads `.env` config, initializes SQLite and 180-day periodic cleanup, builds `aiogram` `Bot`/`Dispatcher`, injects `dp.workflow_data["config"]`, registers routers, and starts long polling.
  - `async def main() -> None` (L42–102)
  - Router registration order (L86–89):
    ```python
    dp.include_router(start.router)
    dp.include_router(admin.router)
    dp.include_router(media.router)  # MUST stay last
    ```
- **`bot/handlers/start.py`** — Onboarding (`/start`), access request/approval callbacks, and `/llmode` toggle. Currently greets users with audio/video instructions only (L33–50, L161–167).
  - `async def cmd_start(message: Message, state: FSMContext | None = None, **kwargs) -> None` (L14)
  - `async def cmd_llmode(message: Message, state: FSMContext | None = None, **kwargs) -> None` (L203)
- **`bot/handlers/admin.py`** — Admin-only router gated by `IsAdminFilter` (`router.message.filter(IsAdminFilter())`, L16): `/users`, `/approve`, `/revoke`, `/stats`.
  - `async def cmd_stats(message: Message, state: FSMContext | None = None, **kwargs) -> None` (L117)
- **`bot/handlers/media.py`** — Owns all media intake handlers, the processing pipeline, speaker-naming FSM/callbacks, `action_items:{id}`, and `translate_{id}`.
  - Message handler registration order inside `media.router`:
    1. `@router.message(F.voice)` -> `handle_voice` (L522)
    2. `@router.message(F.video_note)` -> `handle_video_note` (L529)
    3. `@router.message(F.video)` -> `handle_video` (L536)
    4. `@router.message(F.audio)` -> `handle_audio` (L543)
    5. `@router.message(F.document)` -> `handle_document` (L550)
    6. `@router.message(StateFilter(SpeakerNamingStates.waiting_for_name), F.text.startswith("/"))` -> `handle_rename_command_interrupt` (L1004)
    7. `@router.message(StateFilter(SpeakerNamingStates.waiting_for_name), F.text)` -> `handle_rename_text_input` (L1011)
  - Callback handlers reused by YouTube rows:
    - `@router.callback_query(F.data.startswith("action_items:"))` -> `async def handle_action_items_callback(callback: CallbackQuery, state: FSMContext | None = None, **kwargs) -> None` (L1083–1238)
    - `@router.callback_query(F.data.startswith("translate_"))` -> `async def handle_translate_callback(callback: CallbackQuery, **kwargs) -> None` (L1243–1329)
  - Keyboard builder:
    - `def build_transcription_keyboard(transcription_id: int, language: str | None, speakers_count: int, *, has_custom_names: bool = False) -> InlineKeyboardMarkup` (L103–137)

### Router Order & FSM Interaction Analysis
- Outside `SpeakerNamingStates.waiting_for_name`, the bot currently has **no** `F.text` handler; non-command text messages are ignored.
- Inside `SpeakerNamingStates.waiting_for_name`, `handle_rename_text_input` catches **any** non-slash `F.text` message and validates it with `validate_speaker_name()` (`bot/services/transcriber.py:369–393`), which accepts any single-line string `1..50` chars not starting with `/`.
- A short YouTube URL such as `https://youtu.be/dQw4w9WgXcQ` (28 chars) or `youtu.be/dQw4w9WgXcQ` (20 chars) passes `validate_speaker_name()`. A longer watch URL (>50 chars) fails validation with `"❌ Имя слишком длинное"`.
- Consequence for handler placement:
  - If the YouTube URL handler is placed **after** `handle_rename_text_input`, pasting a YouTube link during speaker naming either saves the URL as a speaker name or returns a speaker-name length error.
  - If placed in a new `bot/handlers/youtube.py` (`youtube.router`) registered in `bot/main.py` **before** `media.router` (`start` -> `admin` -> `youtube` -> `media`) — or on `media.router` **before** `handle_rename_text_input` — its filter MUST match only messages containing a YouTube URL (so regular speaker-name inputs still fall through to `handle_rename_text_input`), AND the handler MUST call `await clear_active_naming_state(message.bot, state)` (from `bot.handlers.media`, L74–100) before processing, matching `cmd_start`, `cmd_llmode`, `admin.py`, and `_handle_media_item`.

## 2. Data Layer

- **`bot/database/db.py`** — Async SQLite wrapper (`Database`, singleton `get_db()`), DB path `data/bot.db`. Schema evolves via idempotent `ALTER TABLE` statements in `Database.init()` (L62–72).
- **`users` table (L33–40):** `user_id` (PK), `username`, `full_name`, `status` (`pending`|`approved`|`rejected`), `llm_mode` (`paid`|`free`, default `paid`), `created_at`.
- **`transcriptions` table (L43–60):**
  - Columns: `id` (PK), `user_id` (FK -> `users.user_id`), `file_name` (TEXT), `file_type` (TEXT), `duration_seconds` (REAL), `language` (TEXT), `speakers_count` (INTEGER), `status` (`processing`|`completed`|`failed`), `created_at`, `completed_at`, `raw_text` (TEXT), `formatted_text` (TEXT), `speaker_names` (TEXT/JSON), `speaker_names_sources` (TEXT/JSON).
  - Index: `idx_transcriptions_status ON transcriptions (status)` (L75–76).
- Key methods:
  - `async def add_transcription(self, user_id: int, file_name: str, file_type: str, duration_seconds: float = 0) -> int` (L135)
  - `async def complete_transcription(self, transcription_id: int, language: str = None, speakers_count: int = None) -> None` (L152)
  - `async def fail_transcription(self, transcription_id: int) -> None` (L169)
  - `async def save_raw_text(self, transcription_id: int, text: str) -> None` (L179)
  - `async def save_formatted_text(self, transcription_id: int, text: str) -> None` (L197)
  - `async def get_transcription(self, transcription_id: int) -> Optional[dict]` (L378) — returns all columns plus decoded `speaker_names: dict` and `speaker_names_sources: dict`.
  - `async def cleanup_old_raw_texts(self, retention_days: int = 180) -> int` (L398) — clears `raw_text`, `formatted_text`, `speaker_names`, `speaker_names_sources` older than 180 days while keeping metadata rows intact. Works identically for YouTube rows with no changes required.
  - `async def get_stats(self) -> dict` (L421–467):
    - Counts `SELECT COUNT(*) FROM transcriptions WHERE status = 'completed'` (L442).
    - Sums `SELECT COALESCE(SUM(duration_seconds), 0) FROM transcriptions WHERE status = 'completed'` (L446–448).
    - Displayed in `bot/handlers/admin.py:144–145` as `📝 Расшифровок` and `⏱ Обработано аудио`.
  - `async def get_balance(self, initial_balance: float = 50.0, rate_per_hour: float = 0.17) -> dict` (L469–501):
    - Queries:
      ```sql
      SELECT COALESCE(SUM(duration_seconds), 0) FROM transcriptions
      WHERE status = 'completed'
      ```
    - **No `file_type` filter exists.** Currently `file_type` values are `"voice"`, `"video_note"`, `"video"`, `"audio"`, `"unknown"`. If YouTube subtitle rows are inserted with `file_type = 'youtube'` (or `'youtube_subtitles'`) and real video `duration_seconds` (e.g., 3600–7200s), `get_balance()` will wrongly deduct AssemblyAI credits (`$0.17/hr`) and can falsely block real audio jobs in `_process_media` (`bot/handlers/media.py:199–211`). Filtering `AND COALESCE(file_type, '') != 'youtube'` isolates AssemblyAI balance accounting while keeping `duration_seconds` accurate for YouTube rows.

## 3. Similar Features & Historical Context (`4dea085`)

- **Previous YouTube integration (removed in `4dea085`):**
  - Verified directly via `git show 4dea085 -- bot/services/youtube.py`: the removed implementation used `yt-dlp` with `'skip_download': True`, `'writesubtitles': True`, `'writeautomaticsub': True`, `'subtitleslangs': ['ru', 'en', '.*']`, and called both `ydl.extract_info(url, download=False)` AND `ydl.download([url])`, reading `.vtt`/`.srt` files from disk and relying on a manual `cookies.txt` file in the repo root to work around bot-check / wildcard multi-language subtitle bursts.
  - Verification of the current codebase (`bot/main.py`, `bot/config.py`, `bot/handlers/*`, `bot/services/*`, `bot/database/db.py`, `requirements.txt`, `Dockerfile`, `docker-compose.yml`, `.env.example`) confirms **zero** leftover YouTube code, dependencies, or environment variables remain.
- **Media transcription pipeline (`bot/handlers/media.py:175–447`, `_process_media`)**:
  - Demonstrates the end-to-end UX pattern: authorization check (`is_user_authorized`), duration check against `config.app.max_audio_duration` (7200s / 2 hours), per-stage status messages, 30s `_heartbeat` background task during LLM calls, DB lifecycle (`add_transcription` -> `complete_transcription` / `fail_transcription`, `save_raw_text`, `save_formatted_text`), HTML-safe chunking (`html.escape(..., quote=False)` + `split_message`), inline keyboard on the final chunk (`build_transcription_keyboard`), and `.txt` export via `TEMP_DIR` + `uuid4` + `FSInputFile` + `finally: cleanup_temp_file(txt_path)`.
- **Meeting outcomes / action items (`bot/services/formatter.py:758–890`, `bot/handlers/media.py:1083–1238`)**:
  - Demonstrates non-verbatim OpenRouter usage bypassing the verbatim length guard: uses `_sync_call_openrouter_raw` + `_get_models(mode)` + `asyncio.wait_for(..., timeout=LLM_TOTAL_TIMEOUT)` + random-nonce XML delimiters (`<transcript_{nonce}>`) to isolate untrusted input from prompt instructions, plus in-memory duplicate-request guard (`_active_action_items_requests`) and `InaccessibleMessage`-safe `bot.send_message` / `bot.send_document`.

## 4. Integration Points

- **Authorization (`bot/services/auth.py`)**:
  - `async def is_user_authorized(message: Message, config=None) -> bool` (L22–54) — checks admin/approved status and sends localized rejection/pending/onboarding prompt automatically.
  - `async def is_user_id_authorized(user_id: int, config=None) -> bool` (L9–19) — boolean check used by callbacks.
- **Inline buttons & existing callbacks (`bot/handlers/media.py`)**:
  - `build_transcription_keyboard(transcription_id, language, speakers_count=0)` (L103–137):
    - `speakers_count >= 2` -> adds `rename_start:{id}` (omitted when `speakers_count` is `0` or `1`).
    - Always adds `📋 Решения и задачи` (`action_items:{id}`).
    - `language != "ru"` -> adds `🇷🇺 Перевести на русский` (`translate_{id}`).
  - `handle_action_items_callback` (L1083–1238):
    - Reads `record.get("raw_text") or record.get("formatted_text")` (L1118).
    - Validates non-empty speech via `extract_meaningful_text(source_text)` (`bot/services/transcriber.py:432–449`) — works cleanly on plain subtitle text without speaker headers.
    - When `speakers_count` is `0` or `1`: skips AI speaker-name extraction (`filter_ai_speaker_names` returns `{}` when `speakers_count < 2`), `merge_ai_speaker_names(tid, {})` is a safe no-op, and mismatch notices are skipped.
    - Exports `.txt` with `filename=f"{file_name}_итоги.txt"` when plain output > 4000 chars (L1207–1222).
  - `handle_translate_callback` (L1243–1329):
    - Reads `record.get("raw_text")` (L1263) — NOT `formatted_text`.
    - Calls `format_with_llm(dialogue_text, target_language="ru", mode=llm_mode)` (L1291).
    - Escapes HTML, splits via `split_message`, and sends Telegram messages only (no `.txt` export, no `clear_active_naming_state`, no duplicate-click lock).
- **OpenRouter LLM service (`bot/services/formatter.py`)**:
  - `FAST_PAID_MODELS = ["openai/gpt-4o-mini", "anthropic/claude-3-haiku"]` (L257–260)
  - `LLM_TOTAL_TIMEOUT = 90.0` (L394)
  - `async def _get_models(mode: str = "paid") -> list[str]` (L327–360) — merges paid (if `mode == "paid"`), `config.openrouter.models`, and cached dynamically discovered `:free` models with `context_length >= 16000`.
  - `async def format_with_llm(text: str, language: str = "", duration_seconds: float = 0.0, target_language: str | None = None, mode: str = "paid", models: list[str] | None = None) -> FormattedResult` (L396–437)
  - `def _sync_call_openrouter_raw(api_key: str, model: str, prompt: str, *, max_tokens: int, timeout_seconds: float, temperature: float = 0.1) -> str` (L449–504) — reusable low-level OpenRouter call with no verbatim length guard.
  - `async def get_openrouter_balance(api_key: str) -> dict` (L262–291)
- **Config injection (`bot/config.py`, `bot/main.py`)**:
  - `config = kwargs.get("config") or load_config()`; `config.app.max_audio_duration` defaults to `7200` seconds (2 hours) and matches the 2-hour YouTube duration limit.

## 5. Existing Tests

- **Framework & runner:** `pytest>=8.0.0`, `pytest-asyncio>=0.24.0` (`requirements-dev.txt`); `pyproject.toml` sets `asyncio_mode = "auto"`, `testpaths = ["tests"]`, `pythonpath = ["."]`. CI runs `pytest -v` on Python 3.11 (`.github/workflows/ci.yml`).
- **Existing test files:** `test_config.py`, `test_db.py`, `test_formatter.py`, `test_transcriber.py`, `test_speaker_naming.py`, `test_meeting_action_items.py`, `test_media.py`, `test_audio.py`, `test_backup.py`.
- **Representative reusable patterns:**
  - `test_dispatcher_routing_for_commands_non_admin_fallthrough_and_media` (`tests/test_speaker_naming.py:465`) — tests real `Dispatcher(storage=MemoryStorage())` routing and FSM interruption offline.
  - `test_transcriptions_stats_and_balance_accounting` (`tests/test_db.py:82`) — extensible to verify YouTube rows never deduct AssemblyAI balance.

## 6. Shared Utilities

- **`bot/services/audio.py`**: `TEMP_DIR`, `format_duration(seconds)`, `cleanup_temp_file(file_path)`.
- **`bot/services/transcriber.py`**: `split_message(text, max_len=4096)`, `LANGUAGE_MAP`, `_get_language_name(code)`, `LOCALIZATIONS`, `extract_meaningful_text(source_text)`.
- **`bot/handlers/media.py`**: `clear_active_naming_state(bot, state)`, `build_transcription_keyboard(...)`.

## 7. Potential Problems

1. **AssemblyAI balance corruption (`bot/database/db.py:484–488`):** `get_balance()` sums `duration_seconds` of ALL `status = 'completed'` rows regardless of `file_type`. Without excluding YouTube rows (`AND COALESCE(file_type, '') != 'youtube'`), a 2-hour YouTube video subtracts `$0.34` from AssemblyAI balance and can falsely block real audio jobs. `get_stats()` also aggregates all completed rows into `Обработано аудио`.
2. **Verbatim length guard breaks Variant B summarization (`bot/services/formatter.py:241–247`):** `_sync_call_openrouter` rejects any output shorter than input (`len(result) < len(text)`). Variant B detailed summary of a >4000-char YouTube transcript needs a dedicated summarization helper on `_sync_call_openrouter_raw` + `_get_models` (no verbatim guard, bounded `max_tokens`).
3. **Single-shot translation breaks on long YouTube subtitles (`bot/handlers/media.py:1291`, `bot/services/formatter.py:199, 203, 235–240, 394`):** `handle_translate_callback` feeds full `raw_text` into one `format_with_llm(..., target_language="ru")` call (`max_tokens=16000`, `claude-3-haiku` 4K output cap, `>=50%` guard, 60s/90s timeout, no `.txt` export). On a 1–2 hour English video (~50k–110k chars), single-shot full translation will truncate and fail.
4. **Input context-window overflow on 2-hour transcripts in `free` mode (`bot/services/formatter.py:314`):** `_sync_discover_free_models()` includes 16K-context models; a 2-hour transcript (~40k–60k tokens) can cause HTTP 400 errors on small free models before reaching larger-context models.
5. **Regional language subtags (`ru-RU`, `en-US`, `pt-BR`, `zh-Hans`):** Exact checks (`language != "ru"`, `LOCALIZATIONS`, `LANGUAGE_MAP`) misclassify `"ru-RU"` unless normalized to base ISO 639-1 (`code.lower().split("-")[0]`).
6. **Untrusted YouTube titles & subtitle text (HTML injection & filename safety):** Titles and summaries must pass through `html.escape(..., quote=False)` for Telegram output while staying raw in SQLite/`.txt`; video titles used in `.txt` document filenames must be sanitized (strip `/\:*?"<>|` and control chars) and length-capped; subtitle text sent to OpenRouter must be wrapped in per-request random-nonce XML delimiters.
7. **Original video language detection:** When multiple manual tracks exist, selecting the original language requires checking video language metadata (e.g., `info["language"]` or `asr`/default audio track language) rather than picking an arbitrary manual track.
8. **Active live streams (`youtube.com/live/...`):** Active livestreams have `is_live=True` / `duration=0` and rolling/incomplete captions; past live VODs have normal finite duration and static captions.
9. **SSRF / URL parsing safety:** Strict host allowlist (`youtube.com`, `www.youtube.com`, `m.youtube.com`, `youtu.be`) + strict 11-char video ID regex (`^[A-Za-z0-9_-]{11}$`) ensures the bot never fetches arbitrary user-supplied URLs.

## 8. Constraints & Infrastructure

- **Runtime:** Python 3.11 (`python:3.11-slim`), non-root `appuser` (1000:1000), `no-new-privileges:true`, read-only `bot/`, writable `./data:/app/data`, installed system packages `ffmpeg`, `curl`.
- **Network:** Runs on a home machine (residential IP, default Docker bridge network, no VPN/proxy).
- **CI/CD:** GitHub Actions runs `pytest -v` on Python 3.11 (`dev`/`main`, 10m timeout); all tests must be offline/deterministic.
- **Environment variables:** Existing `.env` keys (`MAX_AUDIO_DURATION=7200` matches the 2-hour YouTube limit); no YouTube API key or cookies file required.

## 9. External Libraries (Subtitle Fetching Options Without Cookies)

| Option | Metadata (`title`, `duration`, `is_live`, original language) | Subtitles (manual vs auto) | Dependencies & Footprint | Reliability / Risks (No Cookies, Residential IP) |
|---|---|---|---|---|
| **`youtube-transcript-api` (>=1.x)** + custom metadata fetch | **No** — only returns caption tracks (`video_id`, `language`, `language_code`, `is_generated`); requires a separate InnerTube/watch-page parser for `title`, `duration`, `is_live`, and original language. | **Yes** (`YouTubeTranscriptApi().list(video_id)`). | Small pure-Python package (`requests`, `defusedxml`); blocking -> `asyncio.to_thread`. | Good caption maintenance, but still forces custom InnerTube parsing for duration/title/original language. |
| **Direct InnerTube `/youtubei/v1/player` + `timedtext` via `httpx`** | **Yes (single request)**. | **Yes**. | **Zero new dependencies**. | High maintenance burden against YouTube client-version/PO-token drift. |
| **`yt-dlp` Python API (`extract_info(..., download=False)`) + single track fetch via `httpx`** | **Yes (single extraction)** — `title`, `duration`, `is_live`, `live_status`, `language` (original audio language), `subtitles` (manual), `automatic_captions` (auto) with `json3`/`vtt` URLs. | **Yes** — pick exact 1 chosen track URL and fetch it directly via `httpx` (no `ydl.download`, no wildcard `subtitleslangs`, no media download, no disk I/O). | Single PyPI package `yt-dlp` (~3–5 MB, no extra system binaries needed for subtitle-only); blocking -> `asyncio.to_thread`. | Best upstream maintenance against YouTube changes without cookies; works well on residential IPs for public non-age-restricted videos. Age-restricted/private/members-only videos fail cleanly without cookies. |
