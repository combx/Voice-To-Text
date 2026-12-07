# Deployment & Operations

## Platform & Environment

- **Environment:** Single production instance running on the author's home machine via Docker
  Compose ([Dockerfile](../../../../Dockerfile),
  [docker-compose.yml](../../../../docker-compose.yml)).
- **Container:** `voicetotext-bot` (`restart: unless-stopped`, `network_mode: host`,
  `TZ=Europe/Moscow`).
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

- **Current state:** No automated backup exists for `data/bot.db`.
- **Agreed requirement:** Automated periodic backups of `data/bot.db` must be configured (tracked in
  [backlog.md](../../../../backlog.md)).
- **Recovery:** Stop the container, restore `data/bot.db` into `./data/`, and restart
  `voicetotext-bot`.
