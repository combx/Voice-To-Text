"""Integration tests for crash-safe SQLite backup, retention, and restore."""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from scripts.backup_db import (
    REPO_ROOT,
    backup_sqlite,
    main,
    parse_args,
    prune_old_backups,
    restore_sqlite,
    verify_sqlite_integrity,
)


def _create_sample_db(db_path: Path, value: str = "initial") -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, val TEXT)")
        conn.execute("DELETE FROM items")
        conn.execute("INSERT INTO items (id, val) VALUES (1, ?)", (value,))
        conn.commit()
    finally:
        conn.close()


def _read_sample_value(db_path: Path) -> str:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT val FROM items WHERE id = 1").fetchone()[0]
    finally:
        conn.close()


def test_backup_creates_verified_snapshot_while_db_is_open(tmp_path):
    db_path = tmp_path / "data" / "bot.db"
    db_path.parent.mkdir()
    _create_sample_db(db_path, "live-data")
    backup_dir = tmp_path / "backups"

    # Keep an active writer connection open in WAL mode to simulate running bot
    live_conn = sqlite3.connect(db_path)
    try:
        live_conn.execute("UPDATE items SET val = 'committed-in-wal' WHERE id = 1")
        live_conn.commit()

        backup_path, pruned = backup_sqlite(
            db_path,
            backup_dir,
            keep=14,
            now=datetime(2026, 12, 7, 3, 0, 0),
        )
    finally:
        live_conn.close()

    assert backup_path.name == "bot_20261207_030000.db"
    assert pruned == []
    verify_sqlite_integrity(backup_path)
    assert _read_sample_value(backup_path) == "committed-in-wal"
    assert not list(backup_dir.glob("*.tmp"))


def test_backup_prunes_oldest_and_preserves_unrelated_files(tmp_path):
    db_path = tmp_path / "bot.db"
    _create_sample_db(db_path)
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()

    unrelated = backup_dir / "README.txt"
    unrelated.write_text("keep me", encoding="utf-8")

    start = datetime(2026, 12, 1, 3, 0, 0)
    created = []
    for day in range(5):
        path, _ = backup_sqlite(db_path, backup_dir, keep=3, now=start + timedelta(days=day))
        created.append(path.name)

    remaining = sorted(p.name for p in backup_dir.iterdir())
    assert remaining == ["README.txt", created[2], created[3], created[4]]


def test_prune_sorts_same_second_suffixes_numerically(tmp_path):
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    for name in [
        "bot_20261207_030000.db",
        "bot_20261207_030000_2.db",
        "bot_20261207_030000_10.db",
    ]:
        (backup_dir / name).write_bytes(b"placeholder")

    pruned = prune_old_backups(backup_dir, keep=2)
    assert [p.name for p in pruned] == ["bot_20261207_030000.db"]
    assert sorted(p.name for p in backup_dir.iterdir()) == [
        "bot_20261207_030000_10.db",
        "bot_20261207_030000_2.db",
    ]


def test_backup_fails_cleanly_on_missing_or_corrupt_source(tmp_path):
    backup_dir = tmp_path / "backups"

    with pytest.raises(FileNotFoundError):
        backup_sqlite(tmp_path / "missing.db", backup_dir)

    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database")

    with pytest.raises(sqlite3.DatabaseError):
        backup_sqlite(corrupt_db, backup_dir)

    assert not list(backup_dir.glob("*"))


def test_restore_removes_stale_sidecars_and_rejects_corrupt_backup(tmp_path):
    db_path = tmp_path / "data" / "bot.db"
    db_path.parent.mkdir()
    _create_sample_db(db_path, "good-state")
    backup_dir = tmp_path / "backups"

    backup_path, _ = backup_sqlite(db_path, backup_dir, now=datetime(2026, 12, 7, 3, 0, 0))

    # Overwrite live DB with broken/unwanted data and leave stale crash sidecars on disk
    _create_sample_db(db_path, "bad-state")
    stale_sidecars = [Path(f"{db_path}{ext}") for ext in ("-wal", "-shm", "-journal")]
    for sidecar in stale_sidecars:
        sidecar.write_bytes(b"stale crash recovery data")

    restore_sqlite(backup_path, db_path)

    for sidecar in stale_sidecars:
        assert not sidecar.exists()
    verify_sqlite_integrity(db_path)
    assert _read_sample_value(db_path) == "good-state"

    # Corrupt backup must not overwrite existing DB
    bad_backup = tmp_path / "bad.db"
    bad_backup.write_bytes(b"corrupted")
    with pytest.raises(sqlite3.DatabaseError):
        restore_sqlite(bad_backup, db_path)
    assert _read_sample_value(db_path) == "good-state"


def test_keep_less_than_one_is_rejected_without_deleting_existing_backups(tmp_path):
    db_path = tmp_path / "bot.db"
    _create_sample_db(db_path, "safe")
    backup_dir = tmp_path / "backups"
    existing, _ = backup_sqlite(db_path, backup_dir, keep=5, now=datetime(2026, 12, 7, 3, 0, 0))

    for bad_keep in (0, -1):
        with pytest.raises(ValueError, match="keep"):
            backup_sqlite(db_path, backup_dir, keep=bad_keep)
        with pytest.raises(ValueError, match="keep"):
            prune_old_backups(backup_dir, keep=bad_keep)

    assert main(["--db", str(db_path), "--backup-dir", str(backup_dir), "--keep", "0"]) == 1
    assert existing.exists()


def test_default_cli_paths_anchor_to_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    args = parse_args([])
    assert args.db == REPO_ROOT / "data" / "bot.db"
    assert args.backup_dir == REPO_ROOT / "backups"


def test_cli_backup_and_restore_exit_codes(tmp_path):
    db_path = tmp_path / "bot.db"
    backup_dir = tmp_path / "backups"
    _create_sample_db(db_path, "cli-v1")

    assert main(["--db", str(db_path), "--backup-dir", str(backup_dir), "--keep", "5"]) == 0
    backups = list(backup_dir.glob("bot_*.db"))
    assert len(backups) == 1

    _create_sample_db(db_path, "cli-v2")
    assert main(["--db", str(db_path), "--restore", str(backups[0])]) == 0
    assert _read_sample_value(db_path) == "cli-v1"

    assert main(["--db", str(tmp_path / "nonexistent.db"), "--backup-dir", str(backup_dir)]) == 1
