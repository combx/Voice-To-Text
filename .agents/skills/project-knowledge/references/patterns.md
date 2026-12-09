# Patterns & Conventions

## Project-Specific Code Patterns

- **Blocking HTTP isolation:** Synchronous `httpx` HTTP/2 calls to AssemblyAI and OpenRouter are
  executed inside `asyncio.to_thread` to avoid blocking the `aiogram` event loop
  ([bot/services/transcriber.py](../../../../bot/services/transcriber.py),
  [bot/services/formatter.py](../../../../bot/services/formatter.py)).
- **Prompt compatibility:** System and user formatting instructions are merged into a single `user`
  message for OpenRouter because several free models reject the `system` role
  ([bot/services/formatter.py](../../../../bot/services/formatter.py)).
- **Temp-file lifecycle:** All transient downloads, extracted WAVs, and `.txt` exports are created
  under the OS temp directory (`voicetotext/`) and deleted in `finally` blocks
  ([bot/services/audio.py](../../../../bot/services/audio.py),
  [bot/handlers/media.py](../../../../bot/handlers/media.py)).
- **Graceful LLM degradation:** If OpenRouter is unconfigured, times out, or every model fails
  validation, the bot returns the raw AssemblyAI transcript rather than failing the job.
- **Configuration injection:** `config` is placed in `Dispatcher.workflow_data["config"]` with
  `load_config()` fallback in handlers ([bot/main.py](../../../../bot/main.py)).
- **HTML & `InaccessibleMessage` safety:** Under global `ParseMode.HTML`, user-supplied speaker
  names, prompt quotes, renamed transcripts, and translations are escaped via
  `html.escape(..., quote=False)` for Telegram output while SQLite storage and `.txt` exports stay
  raw; `split_message` avoids cutting inside HTML entities
  ([bot/services/transcriber.py](../../../../bot/services/transcriber.py)). Long-lived
  transcription callbacks in [bot/handlers/media.py](../../../../bot/handlers/media.py) send replies
  via `bot.send_message`/`bot.send_document` rather than `callback.message.answer` so buttons
  remain usable on messages older than 48 hours (`InaccessibleMessage`); onboarding/approval
  callbacks in [bot/handlers/start.py](../../../../bot/handlers/start.py) still edit in place via
  `callback.message.edit_text`.
- **Atomic FSM transitions:** In-memory `aiogram` FSM transitions (advancing `current_step` or
  calling `state.clear()`) commit before any Telegram network `await` so concurrent double-taps
  cannot duplicate outputs or raise `KeyError` ([bot/handlers/media.py](../../../../bot/handlers/media.py)).

## Telegram UX Conventions

- **Interface language:** Bot status messages, menus, errors, and admin commands are in Russian.
  Transcription headers and summary titles follow the detected audio language using `LOCALIZATIONS`
  (`ru` / `en`, defaulting to `en`; see
  [bot/services/transcriber.py](../../../../bot/services/transcriber.py)).
- **Status updates:** Keep separate per-stage status messages plus 30-second heartbeat messages
  during AssemblyAI and OpenRouter stages.
- **Summary placement:** Place the summary at the **top** when audio duration exceeds 40 seconds
  (or during Russian translation), and at the **bottom** when duration is ≤40 seconds
  ([bot/services/formatter.py](../../../../bot/services/formatter.py)).
- **Speaker & output formatting:** Speakers are prefixed with color emojis from `SPEAKER_COLORS`
  and `[MM:SS]` timestamps. Messages exceeding 4096 chars split on newline boundaries; outputs
  exceeding 4000 chars also attach a `.txt` document.
- **Interactive controls:** Use inline buttons for access requests, admin approval/rejection,
  post-transcription speaker naming (`🏷 Назвать спикеров` / `🏷 Изменить имена` on the final chunk
  when `speakers_count >= 2`, using step-by-step prompts with ~100-char quote snippets,
  `⏭ Пропустить`, and `❌ Отмена`), and on-demand Russian translation (shown on the final chunk
  when detected language ≠ `ru`).

## Business Rules

- **Authorization & ownership:** `ADMIN_ID` is always authorized and may access any transcription.
  Other users follow `pending` → `approved` / `rejected` via admin inline buttons or `/approve` /
  `/revoke`. On `/start`, rejected users are instructed to contact the administrator, who can
  reinstate access via `/approve <user_id>` ([bot/handlers/start.py](../../../../bot/handlers/start.py),
  [bot/handlers/admin.py](../../../../bot/handlers/admin.py)). Speaker-naming and translation
  callbacks enforce both user authorization and transcription ownership (owner or `ADMIN_ID`).
- **Speaker naming:** Per-transcription only; names are single-line, 1–50 chars, and never start
  with `/`. Any new command or intake handler registered before `media.router` must explicitly call
  `clear_active_naming_state()` ([bot/handlers/media.py](../../../../bot/handlers/media.py)) so
  incoming `/` commands or new media drop an active naming draft without saving. Replacement is
  instant, free, and deterministic, preserving speaker color emojis and `[MM:SS]` timestamps
  ([bot/services/transcriber.py](../../../../bot/services/transcriber.py)); inflected Russian
  forms in summaries (e.g. «Спикера 1») are an accepted limitation of zero-LLM substitution.
  Skipping all speakers with no changes replies without resending the transcript.
- **LLM mode & fallback chain:** Default per-user `llm_mode` is `paid` (toggleable via
  `/llmode paid|free`). `paid` tries `FAST_PAID_MODELS` first, then falls back through
  `OPENROUTER_MODELS` and cached auto-discovered `:free` models (context ≥16K). `free` skips paid
  models.
- **Verbatim integrity guard:** LLM formatting output is rejected if shorter than the input text
  (preventing silent truncation); translation output is rejected if shorter than 50% of input length.
- **Balance accounting:** AssemblyAI remaining balance is computed locally in SQLite from
  `ASSEMBLYAI_INITIAL_BALANCE - hours_completed * ASSEMBLYAI_RATE_PER_HOUR` and blocks jobs when
  estimated cost exceeds remaining balance. OpenRouter balance is fetched live from `/v1/credits`.

## Git Workflow

- **`main`** — Production-ready branch. Never push to `main` without explicit user approval.
- **`dev`** — Active development branch (branched from `main`). Feature work and spec
  implementations happen on `dev` (or feature branches merged into `dev`) and merge to `main` only
  after verification.

## Testing, Verification & Quality Gates

- **Automated tests:** `pytest` suite under [tests/](../../../../tests/) configured via
  [pyproject.toml](../../../../pyproject.toml) and
  [requirements-dev.txt](../../../../requirements-dev.txt). Covers deterministic contracts for
  config loading, SQLite schema/migrations/stats/balance (real temp SQLite), audio format/duration
  helpers, AssemblyAI REST client & rendering/splitting (HTTP-boundary mocks), OpenRouter fallback/
  verbatim guards/discovery/balance (HTTP-boundary mocks), speaker-naming FSM/Dispatcher routing/
  callback security (`MemoryStorage` + temp SQLite), and online SQLite backup/pruning/restore.
- **CI:** GitHub Actions workflow [.github/workflows/ci.yml](../../../../.github/workflows/ci.yml)
  runs `pytest -v` on Python 3.11 for pushes and pull requests targeting `dev` and `main`
  (`contents: read`, 10-minute job timeout).
- **Manual verification:** Live Telegram handler flows, `ffmpeg`/`ffprobe` media extraction, and
  end-to-end cloud API calls are verified manually in Telegram against a running bot instance.
- **Security gates:** Keep `.env`, `.env.*` (except `.env.example`), `data/bot.db` (plus `-wal`,
  `-shm`, `-journal` sidecars), and `backups/` out of Git ([.gitignore](../../../../.gitignore))
  and Docker images ([.dockerignore](../../../../.dockerignore)); never log API tokens or secrets.
