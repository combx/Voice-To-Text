"""Tests for Packet 4 infrastructure hardening, heartbeat healthcheck, alerts, and env isolation."""

import asyncio
import contextlib
import http.client
import importlib
import json
import os
import sqlite3
import sys
import urllib.error
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import bot.config as bot_config
import bot.handlers.youtube as yt_handler
import bot.healthcheck as healthcheck
import bot.main as bot_main
import bot.services.youtube as yt_service
import scripts.backup_db as backup_db


# ─── 1. Heartbeat healthcheck (shared with Dockerfile CMD) ──────────


async def test_heartbeat_healthcheck_fresh_stale_loop_and_transient_error(tmp_path, monkeypatch):
    hb_path = tmp_path / "bot_health"
    assert healthcheck.is_heartbeat_healthy(hb_path) is False
    monkeypatch.setattr(healthcheck, "HEARTBEAT_FILE", hb_path)
    assert healthcheck.main() == 1

    healthcheck.write_heartbeat(hb_path)
    assert hb_path.is_file()
    assert healthcheck.is_heartbeat_healthy(hb_path, max_age_seconds=90.0) is True
    assert healthcheck.main() == 0

    # Simulate stale heartbeat older than 90s
    old_ts = hb_path.stat().st_mtime - 120.0
    os.utime(hb_path, (old_ts, old_ts))
    assert healthcheck.is_heartbeat_healthy(hb_path, max_age_seconds=90.0) is False
    assert healthcheck.main() == 1

    # _periodic_heartbeat must loop across >=2 ticks, survive a transient OSError, and refresh stale mtime
    write_calls = 0
    real_write = healthcheck.write_heartbeat

    def flaky_write(path):
        nonlocal write_calls
        write_calls += 1
        if write_calls == 2:
            raise OSError("transient tmpfs hiccup")
        real_write(path)

    monkeypatch.setattr(bot_main, "write_heartbeat", flaky_write)
    task = asyncio.create_task(bot_main._periodic_heartbeat(hb_path, interval_seconds=0.02))
    await asyncio.sleep(0.08)
    assert not task.done()
    assert write_calls >= 3
    assert healthcheck.is_heartbeat_healthy(hb_path, max_age_seconds=90.0) is True
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


# ─── 2. yt-dlp cachedir=False & YouTubeAuthError precedence ─────────


def test_sync_extract_youtube_info_cachedir_unicode_cookies_and_warning_precedence(
    monkeypatch, tmp_path
):
    class _FakeDownloadError(Exception):
        pass

    captured = {}

    def _install_fake(behavior):
        fake_utils = ModuleType("yt_dlp.utils")
        fake_utils.DownloadError = _FakeDownloadError
        fake_ytdlp = ModuleType("yt_dlp")
        fake_ytdlp.utils = fake_utils

        class _FakeYDL:
            def __init__(self, opts):
                captured["opts"] = opts

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, url, download=True):
                return behavior(url, captured["opts"])

        fake_ytdlp.YoutubeDL = _FakeYDL
        monkeypatch.setitem(sys.modules, "yt_dlp", fake_ytdlp)
        monkeypatch.setitem(sys.modules, "yt_dlp.utils", fake_utils)

    # 1. cachedir=False is always set; non-UTF-8 cookies file does not crash extraction
    bad_utf8 = tmp_path / "bad_cookies.txt"
    bad_utf8.write_bytes(b"\xff\xfeinvalid utf-16 bytes")
    _install_fake(lambda url, opts: {"title": "OK", "duration": 30})
    yt_service._sync_extract_youtube_info(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ", cookies_file=str(bad_utf8)
    )
    assert captured["opts"]["cachedir"] is False
    assert "cookiefile" not in captured["opts"]

    # 2. DownloadError with bot check / rotated cookies raises YouTubeAuthError
    for msg in (
        "ERROR: Sign in to confirm you're not a bot.",
        "ERROR: The provided YouTube account cookies are no longer valid.",
    ):
        _install_fake(lambda url, opts, m=msg: (_ for _ in ()).throw(_FakeDownloadError(m)))
        with pytest.raises(yt_service.YouTubeAuthError):
            yt_service._sync_extract_youtube_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    # 3. Downgraded warnings: age-restricted and private MUST raise YouTubeVideoUnavailableError (NOT YouTubeAuthError!)
    for warn_msg in (
        "Sign in to confirm your age. This video may be inappropriate.",
        "Private video. Sign in if you've been granted access.",
    ):
        def _warn_unavail(url, opts, m=warn_msg):
            opts["logger"].warning(m)
            return {"title": "Restricted", "subtitles": {}, "automatic_captions": {}}

        _install_fake(_warn_unavail)
        with pytest.raises(yt_service.YouTubeVideoUnavailableError) as exc_info:
            yt_service._sync_extract_youtube_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert not isinstance(exc_info.value, yt_service.YouTubeAuthError)

    # 4. Downgraded warnings: LOGIN_REQUIRED and rotated cookies raise YouTubeAuthError
    for warn_msg in (
        "LOGIN_REQUIRED for this video",
        "The provided YouTube account cookies are no longer valid",
    ):
        def _warn_auth(url, opts, m=warn_msg):
            opts["logger"].warning(m)
            return {"title": "Blocked", "subtitles": {}, "automatic_captions": {}}

        _install_fake(_warn_auth)
        with pytest.raises(yt_service.YouTubeAuthError):
            yt_service._sync_extract_youtube_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ")


async def test_youtube_auth_admin_alert_rate_limiting_cookies_and_non_auth_silence(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(yt_handler, "_last_youtube_auth_alert_at", None)
    bot_mock = SimpleNamespace(send_message=AsyncMock())

    # 1. Cooldown deduplication & HTML escaping
    sent_1 = await yt_handler._maybe_notify_admin_youtube_auth(
        bot_mock, 999, "LOGIN_REQUIRED <script>", now=1000.0
    )
    sent_2 = await yt_handler._maybe_notify_admin_youtube_auth(
        bot_mock, 999, "Duplicate within cooldown", now=1000.0 + 3600.0
    )
    sent_3 = await yt_handler._maybe_notify_admin_youtube_auth(
        bot_mock, 999, "Expired again", now=1000.0 + yt_handler.YOUTUBE_AUTH_ALERT_COOLDOWN_SECONDS + 1.0
    )
    assert (sent_1, sent_2, sent_3) == (True, False, True)
    assert "&lt;script&gt;" in bot_mock.send_message.await_args_list[0].args[1]

    # 2. Failed send_message does not arm cooldown
    monkeypatch.setattr(yt_handler, "_last_youtube_auth_alert_at", None)
    failing_bot = SimpleNamespace(send_message=AsyncMock(side_effect=RuntimeError("tg down")))
    assert await yt_handler._maybe_notify_admin_youtube_auth(failing_bot, 999, "err", now=5000.0) is False
    assert yt_handler._last_youtube_auth_alert_at is None

    # 3. _check_cookies_file_readable handles missing, empty, non-UTF-8, and valid files
    assert yt_handler._check_cookies_file_readable(str(tmp_path / "missing.txt")) is not None
    bad_encoding = tmp_path / "utf16.txt"
    bad_encoding.write_bytes(b"\xff\xfe\x00\x00")
    assert "UnicodeDecodeError" in (yt_handler._check_cookies_file_readable(str(bad_encoding)) or "")
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n", encoding="utf-8")
    assert yt_handler._check_cookies_file_readable(str(empty_file)) is not None
    valid_file = tmp_path / "cookies.txt"
    valid_file.write_text(".youtube.com\tTRUE\t/\tTRUE\t0\tk\tv\n", encoding="utf-8")
    assert yt_handler._check_cookies_file_readable(str(valid_file)) is None

    # 4. handle_youtube_link with unreadable cookies + subsequent YouTubeAuthError sends ONLY 1 admin alert
    monkeypatch.setattr(yt_handler, "_last_youtube_auth_alert_at", None)
    monkeypatch.setattr(yt_handler, "is_user_authorized", AsyncMock(return_value=True))
    monkeypatch.setattr(
        yt_handler,
        "fetch_youtube_subtitles",
        AsyncMock(side_effect=yt_service.YouTubeAuthError("LOGIN_REQUIRED")),
    )
    msg_bot = SimpleNamespace(send_message=AsyncMock())
    answers: list[str] = []

    async def _answer(text, **kwargs):
        answers.append(text)

    fake_msg = SimpleNamespace(
        text="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        from_user=SimpleNamespace(id=100),
        bot=msg_bot,
        answer=_answer,
    )
    cfg_bad_cookies = SimpleNamespace(
        bot=SimpleNamespace(admin_id=999),
        app=SimpleNamespace(max_audio_duration=7200, youtube_cookies_file=str(bad_encoding)),
    )
    await yt_handler.handle_youtube_link(fake_msg, state=None, config=cfg_bad_cookies)
    assert msg_bot.send_message.await_count == 1
    assert "UnicodeDecodeError" in msg_bot.send_message.await_args_list[0].args[1]
    assert any("Не удалось получить субтитры" in a for a in answers)

    # 5. Plain non-auth YouTubeFetchError (e.g. HTTP 429 / timeout) sends ZERO admin alerts
    monkeypatch.setattr(yt_handler, "_last_youtube_auth_alert_at", None)
    monkeypatch.setattr(
        yt_handler,
        "fetch_youtube_subtitles",
        AsyncMock(side_effect=yt_service.YouTubeFetchError("HTTP 429")),
    )
    quiet_bot = SimpleNamespace(send_message=AsyncMock())
    quiet_answers: list[str] = []

    async def _quiet_answer(text, **kwargs):
        quiet_answers.append(text)

    quiet_msg = SimpleNamespace(
        text="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        from_user=SimpleNamespace(id=100),
        bot=quiet_bot,
        answer=_quiet_answer,
    )
    cfg_ok = SimpleNamespace(
        bot=SimpleNamespace(admin_id=999),
        app=SimpleNamespace(max_audio_duration=7200, youtube_cookies_file=""),
    )
    await yt_handler.handle_youtube_link(quiet_msg, state=None, config=cfg_ok)
    assert quiet_bot.send_message.await_count == 0
    assert any("Не удалось получить субтитры" in a for a in quiet_answers)


# ─── 3. Backup log rotation, inline comments, alert opt-in & redaction ──


def test_backup_log_rotation_inline_comments_alerts_and_resilience(tmp_path, monkeypatch, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "BOT_TOKEN=123456:SECRET_BACKUP_TOKEN # prod comment\n"
        "export ADMIN_ID=777 # admin id\n",
        encoding="utf-8",
    )
    log_file = tmp_path / "logs" / "backup.log"

    db_path = tmp_path / "bot.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    backup_dir = tmp_path / "backups"
    for _ in range(12):
        rc = backup_db.main(
            [
                "--db",
                str(db_path),
                "--backup-dir",
                str(backup_dir),
                "--log-file",
                str(log_file),
                "--log-max-bytes",
                "1024",
                "--log-backups",
                "2",
            ]
        )
        assert rc == 0

    # When --log-file is active, routine success stays in the rotating log and does not spam stdout
    assert capsys.readouterr().out == ""
    assert log_file.is_file()
    assert (tmp_path / "logs" / "backup.log.1").is_file()
    assert "Backup created and verified" in log_file.read_text(encoding="utf-8")

    # 2. Failed backup WITHOUT --notify-on-error does NOT call Telegram even when --env-file is valid,
    #    and writes the error to --log-file
    urlopen_calls = []

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        urlopen_calls.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return _FakeResp()

    monkeypatch.setattr(backup_db.urllib.request, "urlopen", fake_urlopen)
    rc_no_notify = backup_db.main(
        [
            "--db",
            str(tmp_path / "missing.db"),
            "--backup-dir",
            str(backup_dir),
            "--log-file",
            str(log_file),
            "--env-file",
            str(env_file),
        ]
    )
    assert rc_no_notify == 1
    assert urlopen_calls == []
    assert "Error: Source database not found" in log_file.read_text(encoding="utf-8")

    # 3. Failed backup WITH --notify-on-error sends Telegram alert even when --log-file cannot be opened!
    unwritable_log = tmp_path / "logs"  # a directory path -> IsADirectoryError (OSError)
    rc_notify = backup_db.main(
        [
            "--db",
            str(tmp_path / "missing.db"),
            "--backup-dir",
            str(backup_dir),
            "--log-file",
            str(unwritable_log),
            "--notify-on-error",
            "--env-file",
            str(env_file),
        ]
    )
    assert rc_notify == 1
    assert len(urlopen_calls) == 1
    assert urlopen_calls[0][0] == "https://api.telegram.org/bot123456:SECRET_BACKUP_TOKEN/sendMessage"
    assert urlopen_calls[0][1]["chat_id"] == 777

    # 4. http.client.HTTPException and URLError both redact BOT_TOKEN and log to stderr + file_logger
    for exc in (
        urllib.error.URLError("https://api.telegram.org/bot123456:SECRET_BACKUP_TOKEN/sendMessage"),
        http.client.InvalidURL("URL '/bot123456:SECRET_BACKUP_TOKEN/sendMessage' invalid"),
    ):
        monkeypatch.setattr(
            backup_db.urllib.request, "urlopen", lambda req, timeout=None, e=exc: (_ for _ in ()).throw(e)
        )
        ok = backup_db.send_telegram_alert("test alert", env_file=env_file)
        assert ok is False
        stderr = capsys.readouterr().err
        assert "SECRET_BACKUP_TOKEN" not in stderr
        assert "<REDACTED>" in stderr

    # 5. Malformed token never reaches urlopen
    bad_env = tmp_path / "bad.env"
    bad_env.write_text("BOT_TOKEN=bad token with spaces\nADMIN_ID=777\n", encoding="utf-8")
    urlopen_calls.clear()
    monkeypatch.setattr(backup_db.urllib.request, "urlopen", fake_urlopen)
    assert backup_db.send_telegram_alert("test", env_file=bad_env) is False
    assert urlopen_calls == []


# ─── 4. Reloading bot.config never reads .env from disk ─────────────


def test_reloading_bot_config_does_not_load_dotenv_from_disk(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "BOT_TOKEN=leaked-token\nADMIN_ID=123\nYOUTUBE_COOKIES_FILE=/bad\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    importlib.reload(bot_config)
    with pytest.raises(ValueError, match="BOT_TOKEN"):
        bot_config.load_config()
