"""Integration tests for the SQLite database layer."""

import aiosqlite
import pytest

from bot.database.db import Database


@pytest.fixture
async def db(tmp_path):
    database = Database(db_path=tmp_path / "test_bot.db")
    await database.init()
    return database


async def test_init_is_idempotent_and_migrates_legacy_schema(tmp_path):
    legacy_path = tmp_path / "legacy.db"
    async with aiosqlite.connect(legacy_path) as conn:
        await conn.execute(
            "CREATE TABLE users (user_id INTEGER PRIMARY KEY, username TEXT, "
            "full_name TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        await conn.execute(
            "CREATE TABLE transcriptions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "user_id INTEGER NOT NULL, file_name TEXT, file_type TEXT, "
            "duration_seconds REAL, language TEXT, speakers_count INTEGER, "
            "status TEXT NOT NULL DEFAULT 'pending', "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, completed_at TIMESTAMP)"
        )
        await conn.execute(
            "INSERT INTO users (user_id, username, full_name, status) "
            "VALUES (1, 'alice', 'Alice', 'approved')"
        )
        await conn.execute(
            "INSERT INTO transcriptions (id, user_id, file_name, file_type, duration_seconds, status) "
            "VALUES (1, 1, 'old.ogg', 'voice', 30.0, 'completed')"
        )
        await conn.commit()

    database = Database(db_path=legacy_path)
    await database.init()
    await database.init()  # Second init must succeed without error

    migrated_user = await database.get_user(1)
    assert migrated_user["llm_mode"] == "paid"

    assert await database.get_raw_text(1) is None
    await database.save_raw_text(1, "backfilled")
    assert await database.get_raw_text(1) == "backfilled"


async def test_user_lifecycle_and_llm_mode(db):
    await db.add_user(10, "bob", "Bob", status="pending")
    # Duplicate insert must be ignored rather than resetting state
    await db.add_user(10, "bob2", "Bob Changed", status="approved")

    user = await db.get_user(10)
    assert user["status"] == "pending"
    assert user["llm_mode"] == "paid"
    assert user["full_name"] == "Bob"

    await db.update_user_status(10, "approved")
    await db.update_user_llm_mode(10, "free")
    updated = await db.get_user(10)
    assert updated["status"] == "approved"
    assert updated["llm_mode"] == "free"
    assert len(await db.get_all_users()) == 1


async def test_transcriptions_stats_and_balance_accounting(db):
    await db.add_user(1, "u1", "User One", status="approved")
    await db.add_user(2, "u2", "User Two", status="pending")
    await db.add_user(3, "u3", "User Three", status="rejected")

    t1 = await db.add_transcription(1, "call1.mp3", "audio", 3600.0)
    await db.complete_transcription(t1, language="ru", speakers_count=2)
    await db.save_raw_text(t1, "raw transcript")

    # Failed and still-processing jobs must not count toward completed stats or spent balance
    t2 = await db.add_transcription(1, "broken.mp3", "audio", 7200.0)
    await db.fail_transcription(t2)
    await db.add_transcription(1, "inflight.mp3", "audio", 1800.0)

    assert await db.get_raw_text(t1) == "raw transcript"
    assert await db.get_raw_text(9999) is None

    stats = await db.get_stats()
    assert stats["total_users"] == 3
    assert stats["approved_users"] == 1
    assert stats["pending_users"] == 1
    assert stats["rejected_users"] == 1
    assert stats["total_transcriptions"] == 1
    assert stats["total_duration"] == 3600.0
    assert stats["total_duration_formatted"] == "1ч 0мин"

    balance = await db.get_balance(initial_balance=50.0, rate_per_hour=0.17)
    assert balance["spent"] == 0.17
    assert balance["remaining"] == 49.83
    assert balance["hours_used"] == 1.0


async def test_balance_clamps_to_zero_when_overspent(db):
    await db.add_user(1, "u1", "User One", status="approved")
    t1 = await db.add_transcription(1, "long.mp3", "audio", 36000.0)  # 10 hours
    await db.complete_transcription(t1)

    balance = await db.get_balance(initial_balance=1.0, rate_per_hour=0.5)
    assert balance["spent"] == 5.0
    assert balance["remaining"] == 0
    assert balance["hours_remaining"] == 0.0


async def test_cleanup_old_raw_texts_clears_expired_only_and_preserves_balance(db):
    await db.add_user(1, "u1", "User One", status="approved")

    old_completed_id = await db.add_transcription(1, "old.mp3", "audio", 3600.0)
    await db.complete_transcription(old_completed_id, language="ru", speakers_count=2)
    await db.save_raw_text(old_completed_id, "expired completed transcript")

    old_uncompleted_id = await db.add_transcription(1, "stale.mp3", "audio", 600.0)
    await db.save_raw_text(old_uncompleted_id, "expired without completed_at")

    near_boundary_id = await db.add_transcription(1, "fresh.mp3", "audio", 1800.0)
    await db.complete_transcription(near_boundary_id, language="en", speakers_count=1)
    await db.save_raw_text(near_boundary_id, "still within 180 days")

    # Bracket the 180-day cutoff: -181 days (expired) vs -179 days (retained), plus NULL completed_at
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute(
            "UPDATE transcriptions SET created_at = datetime('now', '-185 days'), "
            "completed_at = datetime('now', '-181 days') WHERE id = ?",
            (old_completed_id,),
        )
        await conn.execute(
            "UPDATE transcriptions SET created_at = datetime('now', '-181 days'), "
            "completed_at = NULL WHERE id = ?",
            (old_uncompleted_id,),
        )
        await conn.execute(
            "UPDATE transcriptions SET created_at = datetime('now', '-179 days'), "
            "completed_at = datetime('now', '-179 days') WHERE id = ?",
            (near_boundary_id,),
        )
        await conn.commit()

    # Exercise the default retention_days=180 contract
    cleared = await db.cleanup_old_raw_texts()
    assert cleared == 2

    # Expired texts are cleared; 179-day-old text stays intact
    assert await db.get_raw_text(old_completed_id) is None
    assert await db.get_raw_text(old_uncompleted_id) is None
    assert await db.get_raw_text(near_boundary_id) == "still within 180 days"

    # Running again is idempotent
    assert await db.cleanup_old_raw_texts() == 0

    # Rows and completed durations remain intact for stats and AssemblyAI balance
    stats = await db.get_stats()
    assert stats["total_transcriptions"] == 2
    assert stats["total_duration"] == 5400.0

    balance = await db.get_balance(initial_balance=50.0, rate_per_hour=0.17)
    assert balance["hours_used"] == 1.5
    assert balance["spent"] == 0.26


async def test_cleanup_old_raw_texts_rejects_non_positive_retention(db):
    with pytest.raises(ValueError, match="retention_days"):
        await db.cleanup_old_raw_texts(retention_days=0)
    with pytest.raises(ValueError, match="retention_days"):
        await db.cleanup_old_raw_texts(retention_days=-5)
