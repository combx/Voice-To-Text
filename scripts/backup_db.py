#!/usr/bin/env python3
"""Crash-safe online SQLite backup, retention rotation, and verified restore."""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

BACKUP_NAME_RE = re.compile(r"^bot_(\d{8})_(\d{6})(?:_(\d+))?\.db$")
REPO_ROOT = Path(__file__).resolve().parent.parent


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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.restore is not None:
            restore_sqlite(args.restore, args.db)
            print(f"Restored verified backup {args.restore} -> {args.db}")
            return 0

        backup_path, pruned = backup_sqlite(args.db, args.backup_dir, keep=args.keep)
        print(
            f"Backup created and verified: {backup_path} "
            f"(pruned {len(pruned)} old backup(s), keeping up to {args.keep})"
        )
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
