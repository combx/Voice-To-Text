# Architecture

## Tech Stack & Rationale

- **Runtime:** Python 3.11 (`python:3.11-slim` in [Dockerfile](../../../../Dockerfile)).
- **Telegram framework:** `aiogram>=3.4.0` with `aiohttp>=3.9.0` (long polling, 300s session timeout
  for media downloads; see [bot/main.py](../../../../bot/main.py)).
- **HTTP client:** `httpx[http2]>=0.27.0` for AssemblyAI, OpenRouter, and YouTube subtitle track
  HTTP calls.
- **YouTube metadata & caption discovery:** `yt-dlp>=2025.1.15` Python API in metadata-only mode
  without media downloads or a JS runtime (see
  [bot/services/youtube.py](../../../../bot/services/youtube.py)).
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
  strict order (`start`, `admin`, `youtube`, then `media` **last** so `media`'s `waiting_for_name`
  catch-all handlers never shadow command or YouTube intake routers), and starts polling.
- [bot/config.py](../../../../bot/config.py) — Loads environment variables into typed config
  dataclasses (including optional `YOUTUBE_COOKIES_FILE`) and defines fallback `DEFAULT_MODELS`.
- [bot/database/db.py](../../../../bot/database/db.py) — Async SQLite wrapper singleton, schema
  initialization and inline auto-migrations, transcript/speaker-name/provenance persistence with
  atomic `BEGIN IMMEDIATE` merges, retention cleanup, usage stats (separating audio and YouTube
  counts), and local AssemblyAI balance estimation (excluding `file_type = 'youtube'`).
- [bot/handlers/start.py](../../../../bot/handlers/start.py) — `/start` (mentioning audio/video and
  YouTube links), access-request and admin approve/reject callbacks, and `/llmode` user toggle
  (clearing active naming FSM on commands).
- [bot/handlers/admin.py](../../../../bot/handlers/admin.py) — Admin-only filter and commands
  (`/users`, `/approve`, `/revoke`, `/stats` with separate YouTube count, clearing active naming
  FSM on commands).
- [bot/handlers/youtube.py](../../../../bot/handlers/youtube.py) — Handles YouTube links (clearing
  active naming FSM), fetches cleaned timestamped subtitles, runs OpenRouter summarization, saves
  `file_type = 'youtube'` records, and delivers Variant B chat + `.txt` output with graceful LLM
  degradation.
- [bot/handlers/media.py](../../../../bot/handlers/media.py) — Handlers for voice, video notes,
  video, audio, and documents; processing pipeline with parallel pre-publish speaker-name detection,
  30s heartbeat, `.txt` export, step-by-step speaker-naming FSM/callbacks (including name reset),
  `action_items:{id}` callback (with sanitized `.txt` names), and `translate_{id}` callback
  (branching to YouTube summary/subtitle translation for `file_type = 'youtube'`).
- [bot/services/auth.py](../../../../bot/services/auth.py) — Authorization checks for media/YouTube
  intake and callback/FSM handlers.
- [bot/services/audio.py](../../../../bot/services/audio.py) — Supported extensions, `ffprobe`
  duration probing, FFmpeg 16 kHz mono WAV extraction, and temp-file cleanup.
- [bot/services/youtube.py](../../../../bot/services/youtube.py) — Strict YouTube URL parsing and
  allowlist, metadata-only `yt-dlp` extraction (with optional in-memory cookie buffer and bot-check
  warning detection), deterministic single-track caption selection, SSRF-validated `httpx` subtitle
  download, `json3`/`vtt` parsing and rolling-cue deduplication with periodic timestamps, and
  shared `.txt` filename sanitization.
- [bot/services/transcriber.py](../../../../bot/services/transcriber.py) — AssemblyAI upload,
  transcript submission, polling, Telegram header/body rendering, speaker-name substitution/snippet/
  validation/AI-filtering helpers, meaningful-text extraction, HTML-safe message splitting, and
  RU/EN localization strings.
- [bot/services/formatter.py](../../../../bot/services/formatter.py) — OpenRouter verbatim
  formatting, summary placement, Russian translation, best-effort speaker-name auto-detection,
  structured meeting action-items extraction/rendering, dedicated YouTube subtitle summarization
  and translation, free-model discovery, and live `/v1/credits` balance fetch.

## External Integrations

| Service / Tool | Purpose | Key Contract |
|---|---|---|
| Telegram Bot API | Polling updates, media downloads, replies, inline buttons | 20 MB standard download limit; 4096-char message limit |
| AssemblyAI API v2 | Audio upload, `universal-2` STT, diarization, language detection | Async job polling up to 30 min; up to 5 concurrent free-tier jobs |
| OpenRouter API v1 | Verbatim formatting, summary, Russian translation, pre-publish speaker detection, action-items extraction, YouTube summarization & translation, `/credits`, `/models` | Paid-first or free-only model chain; 60s/model & 90s total for formatting/translation/action items/YouTube; max 2 models, 10s/model, 15s total, ≤5s post-format wait for speaker detection |
| YouTube (`yt-dlp` + `httpx`) | Video metadata and single subtitle track (`json3`/`vtt`) extraction | Metadata-only extraction (no media download) and HTTPS-allowlisted single-track fetch; see Constraints below and [deployment.md](deployment.md) for caps and optional cookie auth |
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
10. Optional `translate_{id}` callback reads persisted text from SQLite (applying saved
    `speaker_names` for audio rows, or following the YouTube translation rules in
    [patterns.md](patterns.md)), calls OpenRouter, and sends an HTML-escaped Russian translation.
11. **YouTube subtitle flow:** Approved user sends a YouTube video link → `youtube.router` clears
    any active naming FSM, validates the URL and canonicalizes it, fetches metadata and one
    deterministic `json3`/`vtt` track, cleans/deduplicates cues into timestamped paragraphs,
    persists a `file_type = 'youtube'`, `speakers_count = 0` row in `transcriptions`, summarizes
    via OpenRouter, and delivers chat output, `.txt` export, and inline controls per the Variant B
    and degradation rules in [patterns.md](patterns.md).
12. Temporary media, WAV, and uniquely named `.txt` files are removed in `finally` blocks.

## Data Model

SQLite file: `data/bot.db` (mounted persistently via `./data:/app/data`).

- **`users`**: `user_id` (PK), `username`, `full_name`, `status` (`pending` | `approved` |
  `rejected`), `llm_mode` (`paid` | `free`, default `paid`), `created_at`.
- **`transcriptions`**: `id` (PK), `user_id` (FK → `users.user_id`), `file_name`, `file_type`
  (audio/video media types or `'youtube'`), `duration_seconds`, `language`, `speakers_count` (`0`
  for YouTube rows), `status` (`processing` | `completed` | `failed`), `created_at`, `completed_at`,
  `raw_text`, `formatted_text`, `speaker_names` (JSON map of speaker number → display name),
  `speaker_names_sources` (JSON map of speaker number → `ai` | `manual`; legacy `NULL` defaults to
  `manual`). Indexed on `status`. Rows with `file_type = 'youtube'` are excluded from AssemblyAI
  balance and audio-duration stats.

**Schema evolution:** No DB engine migration is planned. Incremental column additions use
idempotent `ALTER TABLE` statements inside `Database.init()` on startup.

## Constraints & Sensitive-Data Boundaries

- **Limits:** `MAX_FILE_SIZE` defaults to 20 MB; `MAX_AUDIO_DURATION` defaults to 2 hours (7200s,
  shared by audio/video and YouTube subtitles); YouTube subtitle download cap is 5 MiB (30s extract
  and HTTP timeouts, ≤3 validated HTTPS redirects); AssemblyAI poll cap is 30 min; OpenRouter chain
  cap is 90s total (60s per model) for formatting, translation, action items, and YouTube
  summarization/translation, and max 2 models / 10s per model / 15s total (≤5s post-format wait)
  for pre-publish speaker-name detection.
- **Quotas:** No per-user quota or restriction on `paid` LLM mode (trusted private user base);
  AssemblyAI spending is guarded by the local estimated balance pre-check (YouTube rows excluded).
- **Secrets:** `BOT_TOKEN`, `ADMIN_ID`, `ASSEMBLYAI_API_KEY`, and `OPENROUTER_API_KEY` live strictly
  in local `.env` (git-ignored) and must never be committed or logged. Optional YouTube session
  cookies (`YOUTUBE_COOKIES_FILE`; see [deployment.md](deployment.md)) are likewise secret and
  excluded by `.gitignore` and `.dockerignore`.
- **User media & retention:** Audio leaves the host to AssemblyAI; transcript and YouTube subtitle
  text leave the host to OpenRouter. Temporary audio and `.txt` files are deleted immediately after
  processing. Local retention for stored transcript/subtitle text and speaker metadata (`raw_text`,
  `formatted_text`, `speaker_names`, `speaker_names_sources` in `data/bot.db`) is **180 days (6
  months)**, enforced automatically on bot startup and every 24 hours via
  `Database.cleanup_old_raw_texts()` ([bot/database/db.py](../../../../bot/database/db.py),
  [bot/main.py](../../../../bot/main.py)). Cleanup clears only those text/PII columns while keeping
  `transcriptions` rows intact so `/stats` and the local AssemblyAI balance guard keep accurate
  `duration_seconds` totals.
