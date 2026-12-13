#!/usr/bin/env python3
"""Crash-safe online SQLite backup, retention rotation, and verified restore."""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

BACKUP_NAME_RE = re.compile(r"^bot_(\d{8})_(\d{6})(?:_(\d+))?\.db$")
_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]+")
_VALID_BOT_TOKEN_RE = re.compile(r"^\d+:[A-Za-z0-9_-]+$")
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_MAX_BYTES = 512 * 1024  # 512 KiB
DEFAULT_LOG_BACKUPS = 2


def _backup_sort_key(path: Path) -> tuple[str, str, int]:
    """Chronological sort key for managed backup filenames."""
    match = BACKUP_NAME_RE.match(path.name)
    assert match is not None
    return (match.group(1), match.group(2), int(match.group(3) or 0))


def _readonly_uri(path: Path) -> str:
    return f"{path.resolve().as_uri()}?mode=ro"


def verify_sqlite_integrity(db_path: Path) -> None:
    """Verify SQLite database passes PRAGMA integrity_check."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    conn = sqlite3.connect(_readonly_uri(db_path), uri=True, timeout=30.0)
    try:
        rows = conn.execute("PRAGMA integrity_check").fetchall()
    finally:
        conn.close()

    if rows != [("ok",)]:
        raise RuntimeError(f"SQLite integrity check failed for {db_path}: {rows}")


def _next_backup_path(backup_dir: Path, now: datetime | None = None) -> Path:
    """Generate a unique timestamped backup filename in backup_dir."""
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    candidate = backup_dir / f"bot_{stamp}.db"
    suffix = 1
    while candidate.exists():
        candidate = backup_dir / f"bot_{stamp}_{suffix}.db"
        suffix += 1
    return candidate


def prune_old_backups(backup_dir: Path, keep: int) -> list[Path]:
    """Delete managed backup files beyond the newest `keep` entries."""
    if keep < 1:
        raise ValueError("keep must be at least 1")
    if not backup_dir.is_dir():
        return []

    managed = sorted(
        (p for p in backup_dir.iterdir() if p.is_file() and BACKUP_NAME_RE.match(p.name)),
        key=_backup_sort_key,
        reverse=True,
    )
    to_remove = managed[keep:]
    for path in to_remove:
        path.unlink()
    return to_remove


def _unlink_with_sidecars(path: Path) -> None:
    """Remove a SQLite file and any journal/WAL/SHM sidecars if present."""
    for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm"), Path(f"{path}-journal")):
        if candidate.exists():
            candidate.unlink()


def backup_sqlite(
    db_path: Path,
    backup_dir: Path,
    keep: int = 14,
    now: datetime | None = None,
) -> tuple[Path, list[Path]]:
    """Create a verified online SQLite backup and prune old backups.

    Uses sqlite3.Connection.backup() so the snapshot is consistent even while
    the bot is running, switches the snapshot to self-contained DELETE journal
    mode, verifies PRAGMA integrity_check on the temporary file, and atomically
    moves it into place.
    """
    if keep < 1:
        raise ValueError("keep must be at least 1")
    if not db_path.is_file():
        raise FileNotFoundError(f"Source database not found: {db_path}")

    backup_dir.mkdir(parents=True, exist_ok=True)
    target = _next_backup_path(backup_dir, now=now)
    tmp_path = backup_dir / f".{target.name}.tmp"

    try:
        # Avoid ?mode=ro on WAL databases because SQLite needs to create -shm if the bot is stopped;
        # enforce read-only access via PRAGMA query_only instead.
        src = sqlite3.connect(db_path, timeout=30.0)
        src.execute("PRAGMA query_only = ON")
        dst = sqlite3.connect(tmp_path)
        try:
            src.backup(dst)
            # Make the backup a self-contained single file with no WAL/SHM sidecars
            dst.execute("PRAGMA journal_mode=DELETE")
        finally:
            dst.close()
            src.close()

        verify_sqlite_integrity(tmp_path)
        tmp_path.replace(target)
    except Exception:
        _unlink_with_sidecars(tmp_path)
        raise

    pruned = prune_old_backups(backup_dir, keep=keep)
    return target, pruned


def restore_sqlite(backup_path: Path, target_db_path: Path) -> None:
    """Restore a verified SQLite backup into target_db_path.

    Run while the bot container is stopped to avoid concurrent writes.
    """
    verify_sqlite_integrity(backup_path)
    target_db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_db_path.parent / f".{target_db_path.name}.restore.tmp"

    try:
        src = sqlite3.connect(_readonly_uri(backup_path), uri=True, timeout=30.0)
        dst = sqlite3.connect(tmp_path)
        try:
            src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")
        finally:
            dst.close()
            src.close()

        verify_sqlite_integrity(tmp_path)
        tmp_path.replace(target_db_path)
        # Remove stale journal/WAL/SHM sidecars so SQLite does not replay old state over restored DB
        for ext in ("-wal", "-shm", "-journal"):
            sidecar = Path(f"{target_db_path}{ext}")
            if sidecar.exists():
                sidecar.unlink()
    except Exception:
        _unlink_with_sidecars(tmp_path)
        raise


def _redact_secret(text: str, token: str = "") -> str:
    redacted = _BOT_TOKEN_RE.sub("bot<REDACTED>", text)
    if token:
        redacted = redacted.replace(token, "<REDACTED>")
    return redacted


def _read_dotenv_values(env_path: Path) -> dict[str, str]:
    """Read KEY=VALUE pairs from a .env file using stdlib only (no external deps)."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return values

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        else:
            # Strip unquoted inline comments (preceded by whitespace), matching python-dotenv
            hash_idx = val.find(" #")
            if hash_idx == -1:
                hash_idx = val.find("\t#")
            if hash_idx != -1:
                val = val[:hash_idx].rstrip()
        if key:
            values[key] = val
    return values


def _resolve_alert_credentials(env_file: Path) -> tuple[str, int] | None:
    """Resolve and validate (BOT_TOKEN, ADMIN_ID) from process env or .env file."""
    env_values = _read_dotenv_values(env_file)
    token = (os.getenv("BOT_TOKEN") or env_values.get("BOT_TOKEN") or "").strip()
    admin_raw = (os.getenv("ADMIN_ID") or env_values.get("ADMIN_ID") or "").strip()
    if not token or not admin_raw:
        return None
    if not _VALID_BOT_TOKEN_RE.fullmatch(token):
        return None
    try:
        admin_id = int(admin_raw)
    except ValueError:
        return None
    return token, admin_id


def _emit_warning(msg: str, file_logger: logging.Logger | None = None) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | Warning: {msg}", file=sys.stderr)
    if file_logger:
        file_logger.warning(msg)


def send_telegram_alert(
    message_text: str,
    *,
    env_file: Path,
    timeout_seconds: float = 15.0,
    file_logger: logging.Logger | None = None,
) -> bool:
    """Send a failure alert via Telegram Bot API using stdlib urllib (never logs secrets)."""
    creds = _resolve_alert_credentials(env_file)
    if creds is None:
        _emit_warning(
            f"Telegram backup alert skipped: valid BOT_TOKEN/ADMIN_ID not found in env or {env_file}",
            file_logger,
        )
        return False

    token, admin_id = creds
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": admin_id, "text": message_text}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError) as exc:
        safe_err = _redact_secret(str(exc), token)
        _emit_warning(f"failed to send Telegram backup alert: {safe_err}", file_logger)
        return False


def _configure_file_logger(
    log_file: Path | None,
    *,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    backup_count: int = DEFAULT_LOG_BACKUPS,
) -> logging.Logger | None:
    """Configure an isolated rotating file logger when --log-file is requested."""
    if log_file is None:
        return None
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(f"backup_db.{id(log_file)}")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in list(log.handlers):
        handler.close()
        log.removeHandler(handler)
    handler = RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    log.addHandler(handler)
    return log


def _close_logger(log: logging.Logger | None) -> None:
    if log is None:
        return
    for handler in list(log.handlers):
        handler.close()
        log.removeHandler(handler)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Online SQLite backup and verified restore for VoiceToText Bot."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=REPO_ROOT / "data" / "bot.db",
        help="Path to SQLite database file (default: <repo>/data/bot.db)",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=REPO_ROOT / "backups",
        help="Directory for backup files (default: <repo>/backups)",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=14,
        help="Number of most recent backups to keep (default: 14)",
    )
    parser.add_argument(
        "--restore",
        type=Path,
        default=None,
        help="Restore this backup file into --db (stop the bot container first)",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional rotating log file path (e.g. backups/backup.log)",
    )
    parser.add_argument(
        "--log-max-bytes",
        type=int,
        default=DEFAULT_LOG_MAX_BYTES,
        help=f"Max bytes before rotating --log-file (default: {DEFAULT_LOG_MAX_BYTES})",
    )
    parser.add_argument(
        "--log-backups",
        type=int,
        default=DEFAULT_LOG_BACKUPS,
        help=f"Number of rotated log files to retain (default: {DEFAULT_LOG_BACKUPS})",
    )
    parser.add_argument(
        "--notify-on-error",
        action="store_true",
        help="Send a Telegram alert to ADMIN_ID on backup/restore failure",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=REPO_ROOT / ".env",
        help="Path to .env file used for BOT_TOKEN and ADMIN_ID when --notify-on-error is set",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    file_logger: logging.Logger | None = None
    try:
        try:
            file_logger = _configure_file_logger(
                args.log_file,
                max_bytes=max(1024, args.log_max_bytes),
                backup_count=max(0, args.log_backups),
            )
        except OSError as exc:
            print(
                f"{datetime.now():%Y-%m-%d %H:%M:%S} | Warning: could not open log file "
                f"{args.log_file}: {exc}",
                file=sys.stderr,
            )

        if args.restore is not None:
            restore_sqlite(args.restore, args.db)
            msg = f"Restored verified backup {args.restore} -> {args.db}"
            if file_logger:
                file_logger.info(msg)
            else:
                print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}")
            return 0

        backup_path, pruned = backup_sqlite(args.db, args.backup_dir, keep=args.keep)
        msg = (
            f"Backup created and verified: {backup_path} "
            f"(pruned {len(pruned)} old backup(s), keeping up to {args.keep})"
        )
        if file_logger:
            file_logger.info(msg)
        else:
            print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}")
        return 0
    except Exception as exc:
        err_msg = f"Error: {exc}"
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {err_msg}", file=sys.stderr)
        if file_logger:
            file_logger.error(err_msg)
        if args.notify_on_error:
            alert_text = (
                "⚠️ VoiceToText Bot: ошибка резервного копирования SQLite\n\n"
                f"База: {args.db}\n"
                f"Причина: {str(exc)[:400]}"
            )
            send_telegram_alert(alert_text, env_file=args.env_file, file_logger=file_logger)
        return 1
    finally:
        _close_logger(file_logger)


if __name__ == "__main__":
    raise SystemExit(main())
