# Deployment & Operations

## Platform & Environment

- **Environment:** Single production instance running on the author's home machine via Docker
  Compose ([Dockerfile](../../../../Dockerfile),
  [docker-compose.yml](../../../../docker-compose.yml)).
- **Container:** `voicetotext-bot` (`restart: unless-stopped`, `network_mode: host`,
  `TZ=Europe/Moscow`). Build context excludes secrets, DB files, backups, and tests via
  [.dockerignore](../../../../.dockerignore).
- **Mounts:** `./bot:/app/bot` (source code) and `./data:/app/data` (persistent SQLite `bot.db`).
- **Networking:** No special VPN or proxy workarounds are currently required.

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
- **Scheduling:** Intended to run daily via host `cron` on the home machine (e.g.
  `0 3 * * * /usr/bin/python3 /path/to/Voice-To-Text/scripts/backup_db.py`). Because the container
  currently runs as `root`, ensure the cron/restore operator has read/write permissions on `./data`
  (hardening the container to non-root is tracked in [backlog.md](../../../../backlog.md)).
- **Recovery:** Stop `voicetotext-bot`, run
  `python3 scripts/backup_db.py --restore backups/<backup_file>.db` (which verifies integrity,
  replaces `data/bot.db` atomically, and removes stale `-wal`/`-shm`/`-journal` sidecars), then
  restart `voicetotext-bot`.
