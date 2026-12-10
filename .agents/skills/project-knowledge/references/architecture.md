# Architecture

## Tech Stack & Rationale

- **Runtime:** Python 3.11 (`python:3.11-slim` in [Dockerfile](../../../../Dockerfile)).
- **Telegram framework:** `aiogram>=3.4.0` with `aiohttp>=3.9.0` (long polling, 300s session timeout
  for media downloads; see [bot/main.py](../../../../bot/main.py)).
- **HTTP client:** `httpx[http2]>=0.27.0` for AssemblyAI and OpenRouter REST calls.
- **Media processing:** System `ffmpeg` and `ffprobe` invoked via `asyncio.create_subprocess_exec`
  (no `pydub` dependency; see [bot/services/audio.py](../../../../bot/services/audio.py)).
- **STT & diarization:** AssemblyAI REST API v2 (`universal-2`, `speaker_labels`,
  `language_detection`; see [bot/services/transcriber.py](../../../../bot/services/transcriber.py)).
- **LLM formatting, speaker detection, action items & translation:** OpenRouter API v1 (`paid` fast
  models with fallback to configured and dynamically discovered `:free` models with context ≥16K;
  see [bot/services/formatter.py](../../../../bot/services/formatter.py)).
- **Database:** Local SQLite via `aiosqlite>=0.19.0` ([bot/database/db.py](../../../../bot/database/db.py)).
- **Configuration & deployment:** `python-dotenv`, Docker & Docker Compose
  ([docker-compose.yml](../../../../docker-compose.yml)).

**Rationale:** Offloading STT and LLM work to cloud APIs keeps home-server CPU/RAM load minimal
(only bot polling and FFmpeg audio extraction run locally) while providing strong speaker
diarization out of the box.

## Project Structure & Components

- [bot/main.py](../../../../bot/main.py) — Entrypoint: loads config, configures stdout logging,
  initializes SQLite, runs startup and 24-hour periodic retention cleanup, registers routers in
  strict order (`start`, `admin`, then `media` **last** so `media`'s `waiting_for_name` catch-all
  handlers never shadow command routers), and starts polling.
- [bot/config.py](../../../../bot/config.py) — Loads environment variables into typed config
  dataclasses and defines fallback `DEFAULT_MODELS`.
- [bot/database/db.py](../../../../bot/database/db.py) — Async SQLite wrapper singleton, schema
  initialization and inline auto-migrations, transcript/speaker-name/provenance persistence with
  atomic `BEGIN IMMEDIATE` merges, retention cleanup, usage stats, and local AssemblyAI balance
  estimation.
- [bot/handlers/start.py](../../../../bot/handlers/start.py) — `/start`, access-request and
  admin approve/reject callbacks, and `/llmode` user toggle (clearing active naming FSM on commands).
- [bot/handlers/admin.py](../../../../bot/handlers/admin.py) — Admin-only filter and commands
  (`/users`, `/approve`, `/revoke`, `/stats`, clearing active naming FSM on commands).
- [bot/handlers/media.py](../../../../bot/handlers/media.py) — Handlers for voice, video notes,
  video, audio, and documents; processing pipeline with parallel pre-publish speaker-name detection,
  30s heartbeat, `.txt` export, step-by-step speaker-naming FSM/callbacks (including name reset),
  `action_items:{id}` callback, and `translate_{id}` callback.
- [bot/services/auth.py](../../../../bot/services/auth.py) — Authorization checks for media intake
  and callback/FSM handlers.
- [bot/services/audio.py](../../../../bot/services/audio.py) — Supported extensions, `ffprobe`
  duration probing, FFmpeg 16 kHz mono WAV extraction, and temp-file cleanup.
- [bot/services/transcriber.py](../../../../bot/services/transcriber.py) — AssemblyAI upload,
  transcript submission, polling, Telegram header/body rendering, speaker-name substitution/snippet/
  validation/AI-filtering helpers, meaningful-text extraction, HTML-safe message splitting, and
  RU/EN localization strings.
- [bot/services/formatter.py](../../../../bot/services/formatter.py) — OpenRouter verbatim
  formatting, summary placement, Russian translation, best-effort speaker-name auto-detection,
  structured meeting action-items extraction/rendering, free-model discovery, and live `/v1/credits`
  balance fetch.

## External Integrations

| Service / Tool | Purpose | Key Contract |
|---|---|---|
| Telegram Bot API | Polling updates, media downloads, replies, inline buttons | 20 MB standard download limit; 4096-char message limit |
| AssemblyAI API v2 | Audio upload, `universal-2` STT, diarization, language detection | Async job polling up to 30 min; up to 5 concurrent free-tier jobs |
| OpenRouter API v1 | Verbatim formatting, summary, Russian translation, pre-publish speaker detection, action-items extraction, `/credits`, `/models` | Paid-first or free-only model chain; 60s/model & 90s total for formatting/translation/action items; max 2 models, 10s/model, 15s total, ≤5s post-format wait for speaker detection |
| `ffmpeg` / `ffprobe` | Media duration check and audio extraction | Outputs 16 kHz mono 16-bit PCM WAV |

## Data Flow

1. Approved user sends voice, video note, audio, video, or supported document in Telegram.
2. Bot validates file format and `MAX_FILE_SIZE`, downloads file to system temp dir (`voicetotext/`).
3. `ffprobe` checks duration against `MAX_AUDIO_DURATION`; local SQLite stats check estimated
   AssemblyAI balance before spending credits.
4. `ffmpeg` extracts 16 kHz mono WAV; a `processing` record is created in `transcriptions`.
5. Audio is uploaded to AssemblyAI and polled (with 30s Telegram heartbeat messages) until completed;
   `transcriptions` is updated with detected language, speaker count, and `raw_text`.
6. OpenRouter formats `raw_text` verbatim with a summary (gracefully falling back to raw text on
   error or timeout). For recordings with `speakers_count >= 2` and meaningful speech, best-effort
   speaker-name auto-detection runs in parallel under its shorter timeout budget (silently
   degrading on timeout or error).
7. Bot persists canonical `formatted_text` (with `Спикер N` labels intact) and any validated
   AI-detected `speaker_names` (`source = "ai"`) in SQLite before sending HTML-escaped chunked
   Telegram messages (≤4096 chars), attaches inline buttons on the final chunk (`rename_start:{id}`
   when `speakers_count >= 2`, `action_items:{id}` always, `translate_{id}` when language ≠ `ru`),
   and sends a `.txt` document if plain output exceeds 4000 chars.
8. Optional speaker-naming flow (`rename_start:{id}`) collects, confirms, or clears
   (`rename_clear:{id}:{step}`) names step-by-step via in-memory `aiogram` FSM and atomically
   updates only touched speakers in SQLite while preserving `ai`/`manual` provenance. When display
   names change, it re-renders from canonical `formatted_text` (or legacy `raw_text`) and sends new
   chunked messages (+ `.txt` if >4000 chars); confirming unchanged AI names replies with
   confirmation only.
9. Optional `action_items:{id}` callback reads canonical `raw_text` (falling back to
   `formatted_text`) plus saved names/sources, calls OpenRouter for structured JSON outcomes and
   action items in the original recording language, applies the speaker-provenance rules in
   [patterns.md](patterns.md), and sends HTML-escaped chunked messages (+ `.txt` if >4000 chars).
10. Optional `translate_{id}` callback reads `raw_text` from SQLite, substitutes any saved
    `speaker_names` before calling OpenRouter, and sends an HTML-escaped Russian translation.
11. Temporary media, WAV, and uniquely named `.txt` files are removed in `finally` blocks.

## Data Model

SQLite file: `data/bot.db` (mounted persistently via `./data:/app/data`).

- **`users`**: `user_id` (PK), `username`, `full_name`, `status` (`pending` | `approved` |
  `rejected`), `llm_mode` (`paid` | `free`, default `paid`), `created_at`.
- **`transcriptions`**: `id` (PK), `user_id` (FK → `users.user_id`), `file_name`, `file_type`,
  `duration_seconds`, `language`, `speakers_count`, `status` (`processing` | `completed` |
  `failed`), `created_at`, `completed_at`, `raw_text`, `formatted_text`, `speaker_names` (JSON map
  of speaker number → display name), `speaker_names_sources` (JSON map of speaker number → `ai` |
  `manual`; legacy `NULL` defaults to `manual`). Indexed on `status`.

**Schema evolution:** No DB engine migration is planned. Incremental column additions use
idempotent `ALTER TABLE` statements inside `Database.init()` on startup.

## Constraints & Sensitive-Data Boundaries

- **Limits:** `MAX_FILE_SIZE` defaults to 20 MB; `MAX_AUDIO_DURATION` defaults to 2 hours (7200s);
  AssemblyAI poll cap is 30 min; OpenRouter chain cap is 90s total (60s per model) for formatting,
  translation, and action items, and max 2 models / 10s per model / 15s total (≤5s post-format
  wait) for pre-publish speaker-name detection.
- **Quotas:** No per-user quota or restriction on `paid` LLM mode (trusted private user base);
  AssemblyAI spending is guarded by the local estimated balance pre-check.
- **Secrets:** `BOT_TOKEN`, `ADMIN_ID`, `ASSEMBLYAI_API_KEY`, and `OPENROUTER_API_KEY` live strictly
  in local `.env` (git-ignored) and must never be committed or logged.
- **User media & retention:** Audio leaves the host to AssemblyAI and transcript text leaves the
  host to OpenRouter. Temporary audio files are deleted immediately after processing. Local
  retention for stored transcript text and speaker metadata (`raw_text`, `formatted_text`,
  `speaker_names`, `speaker_names_sources` in `data/bot.db`) is **180 days (6 months)**, enforced
  automatically on bot startup and every 24 hours via `Database.cleanup_old_raw_texts()`
  ([bot/database/db.py](../../../../bot/database/db.py),
  [bot/main.py](../../../../bot/main.py)). Cleanup clears only those text/PII columns while keeping
  `transcriptions` rows intact so `/stats` and the local AssemblyAI balance guard keep accurate
  `duration_seconds` totals.
