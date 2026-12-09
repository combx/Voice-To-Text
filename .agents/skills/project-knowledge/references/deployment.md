# Deployment & Operations

## Platform & Environment

- **Environment:** Single production instance running on the author's home machine via Docker
  Compose ([Dockerfile](../../../../Dockerfile),
  [docker-compose.yml](../../../../docker-compose.yml)).
- **Container:** `voicetotext-bot` (`restart: unless-stopped`, non-root `appuser` UID/GID
  `1000:1000`, `no-new-privileges:true`, default Docker bridge network, `TZ=Europe/Moscow`,
  `json-file` log rotation `10m` × `3`). Only `bot/` is copied into the image (owned by `root:root`,
  read-only for `appuser`, `PYTHONDONTWRITEBYTECODE=1`), and [.dockerignore](../../../../.dockerignore)
  excludes secrets, DB files, backups, tests, and local media from the build context.
- **Mounts:** `./data:/app/data` only (persistent SQLite `bot.db`). `data/.gitkeep` is tracked in
  Git so fresh checkouts inherit host-user ownership rather than Docker creating `./data` as `root`.
- **Networking:** Default Docker bridge network; no special VPN or proxy workarounds are required.

## Configuration Names

Runtime configuration is loaded from `.env` (see [.env.example](../../../../.env.example) and
[bot/config.py](../../../../bot/config.py)):

- Required: `BOT_TOKEN`, `ADMIN_ID`
- API keys: `ASSEMBLYAI_API_KEY`, `OPENROUTER_API_KEY`
- Tuning: `OPENROUTER_MODELS`, `MAX_AUDIO_DURATION`, `MAX_FILE_SIZE`, `LOG_LEVEL`,
  `ASSEMBLYAI_INITIAL_BALANCE`, `ASSEMBLYAI_RATE_PER_HOUR`

## Routine Delivery & Rollback

- **Delivery path (SDD workflow):** Develop and verify changes on `dev` → obtain explicit user
  approval before merging/pushing to `main` → pull `main` on the home machine and rebuild/restart
  the container via Docker Compose (`docker compose up -d --build`).
- **Direct-operation boundary:** Do not push to `main` or restart/redeploy the production container
  on the home machine without explicit user authorization.
- **Rollback:** Check out the previous known-good `main` commit on the home machine and run
  `docker compose up -d --build`. SQLite schema changes are additive (`ALTER TABLE`), so rolling
  back code remains compatible with existing `data/bot.db`.

## Monitoring & Diagnostics

- **Logs:** Application logs stream to container stdout (`LOG_LEVEL`, default `INFO`); `httpx` and
  `httpcore` are silenced to `WARNING` ([bot/main.py](../../../../bot/main.py)).
- **Operational checks:** Admin command `/stats` reports user counts, completed transcriptions,
  total processed audio duration, estimated AssemblyAI balance, and live OpenRouter balance.
- **Alerting:** No automated external monitoring or alerting is configured yet.

## Backups & Recovery

- **Backup mechanism:** Stdlib Python script [scripts/backup_db.py](../../../../scripts/backup_db.py)
  takes a crash-safe online snapshot via `sqlite3.Connection.backup()`, converts the snapshot to
  self-contained `DELETE` journal mode, verifies `PRAGMA integrity_check`, atomically moves it into
  `./backups/` (anchored to repository root), and prunes older managed backups keeping the 14 most
  recent copies by default (`--keep 14`).
- **Scheduling:** Runs daily at `03:00` via host `cron` for user `dev` (`UID/GID 1000`), logging to
  `backups/backup.log`. Always run `scripts/backup_db.py` (backup and `--restore`) as the non-root
  host user owning `./data` (never via `sudo`) so `data/bot.db` remains writable by `appuser`.
- **Recovery:** Stop `voicetotext-bot`, run
  `python3 scripts/backup_db.py --restore backups/<backup_file>.db` as the UID `1000` host user
  (which verifies integrity, replaces `data/bot.db` atomically, and removes stale
  `-wal`/`-shm`/`-journal` sidecars), then restart `voicetotext-bot`.
