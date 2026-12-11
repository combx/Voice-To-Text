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

    # New speaker-naming columns are migrated and accessible on legacy rows
    legacy_record = await database.get_transcription(1)
    assert legacy_record["formatted_text"] is None
    assert legacy_record["speaker_names"] == {}

    await database.save_formatted_text(1, "🔵 Спикер 1 [00:00]\nПривет")
    await database.save_speaker_names(1, {"1": "Иван <PM>"})
    updated_record = await database.get_transcription(1)
    assert updated_record["formatted_text"] == "🔵 Спикер 1 [00:00]\nПривет"
    assert updated_record["speaker_names"] == {"1": "Иван <PM>"}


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
    await db.save_formatted_text(old_completed_id, "expired formatted transcript")
    await db.save_speaker_names(old_completed_id, {"1": "Иван", "2": "Мария"})

    old_uncompleted_id = await db.add_transcription(1, "stale.mp3", "audio", 600.0)
    await db.save_raw_text(old_uncompleted_id, "expired without completed_at")

    old_formatted_only_id = await db.add_transcription(1, "fmt_only.mp3", "audio", 0.0)
    await db.save_formatted_text(old_formatted_only_id, "formatted only without raw_text")
    await db.save_speaker_names(old_formatted_only_id, {"1": "Ghost"})

    old_sources_only_id = await db.add_transcription(1, "src_only.mp3", "audio", 0.0)
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute(
            "UPDATE transcriptions SET speaker_names_sources = ? WHERE id = ?",
            ('{"1": "ai"}', old_sources_only_id),
        )
        await conn.commit()

    near_boundary_id = await db.add_transcription(1, "fresh.mp3", "audio", 1800.0)
    await db.complete_transcription(near_boundary_id, language="en", speakers_count=1)
    await db.save_raw_text(near_boundary_id, "still within 180 days")
    await db.save_formatted_text(near_boundary_id, "fresh formatted transcript")
    await db.save_speaker_names(near_boundary_id, {"1": "Alice"})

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
            "UPDATE transcriptions SET created_at = datetime('now', '-181 days'), "
            "completed_at = datetime('now', '-181 days') WHERE id = ?",
            (old_formatted_only_id,),
        )
        await conn.execute(
            "UPDATE transcriptions SET created_at = datetime('now', '-181 days'), "
            "completed_at = datetime('now', '-181 days') WHERE id = ?",
            (old_sources_only_id,),
        )
        await conn.execute(
            "UPDATE transcriptions SET created_at = datetime('now', '-179 days'), "
            "completed_at = datetime('now', '-179 days') WHERE id = ?",
            (near_boundary_id,),
        )
        await conn.commit()

    # Exercise the default retention_days=180 contract
    cleared = await db.cleanup_old_raw_texts()
    assert cleared == 4

    # Verify raw SQLite speaker_names_sources column directly (not only decoded dict)
    async with aiosqlite.connect(db.db_path) as conn:
        for expired_id in (old_completed_id, old_formatted_only_id, old_sources_only_id):
            async with conn.execute(
                "SELECT speaker_names_sources FROM transcriptions WHERE id = ?",
                (expired_id,),
            ) as cur:
                assert (await cur.fetchone())[0] is None
        async with conn.execute(
            "SELECT speaker_names_sources FROM transcriptions WHERE id = ?",
            (near_boundary_id,),
        ) as cur:
            assert (await cur.fetchone())[0] is not None

    # Expired texts and speaker names/sources (including raw_text=NULL rows) are cleared
    old_record = await db.get_transcription(old_completed_id)
    assert old_record["raw_text"] is None
    assert old_record["formatted_text"] is None
    assert old_record["speaker_names"] == {}
    assert old_record["speaker_names_sources"] == {}
    assert await db.get_raw_text(old_uncompleted_id) is None

    fmt_only_record = await db.get_transcription(old_formatted_only_id)
    assert fmt_only_record["formatted_text"] is None
    assert fmt_only_record["speaker_names"] == {}
    assert fmt_only_record["speaker_names_sources"] == {}

    fresh_record = await db.get_transcription(near_boundary_id)
    assert fresh_record["raw_text"] == "still within 180 days"
    assert fresh_record["formatted_text"] == "fresh formatted transcript"
    assert fresh_record["speaker_names"] == {"1": "Alice"}
    assert fresh_record["speaker_names_sources"] == {"1": "manual"}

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


async def test_speaker_names_sources_legacy_default_and_atomic_merges(db):
    await db.add_user(1, "u1", "User One", status="approved")
    tid = await db.add_transcription(1, "call.ogg", "voice", 120.0)
    await db.complete_transcription(tid, language="ru", speakers_count=3)

    # Simulate legacy row where speaker_names exists but speaker_names_sources is NULL
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute(
            "UPDATE transcriptions SET speaker_names = ?, speaker_names_sources = NULL WHERE id = ?",
            ('{"1": "Иван"}', tid),
        )
        await conn.commit()

    legacy = await db.get_transcription(tid)
    assert legacy["speaker_names"] == {"1": "Иван"}
    assert legacy["speaker_names_sources"] == {"1": "manual"}

    # Atomic AI merge fills only missing speakers without overwriting legacy manual name
    names, sources, added = await db.merge_ai_speaker_names(
        tid, {"1": "Пётр", "2": "Мария"}
    )
    assert names == {"1": "Иван", "2": "Мария"}
    assert sources == {"1": "manual", "2": "ai"}
    assert added == {"2": "Мария"}

    # Atomic manual update touches only specified keys and preserves untouched AI names
    merged_names, merged_sources = await db.apply_manual_speaker_updates(
        tid,
        draft_names={"1": "Иван", "3": "Анна"},
        draft_sources={"1": "manual", "3": "manual"},
        touched_speakers=["3"],
    )
    assert merged_names == {"1": "Иван", "2": "Мария", "3": "Анна"}
    assert merged_sources == {"1": "manual", "2": "ai", "3": "manual"}

    # Clearing speaker 2 via touched_speakers removes both name and source
    cleared_names, cleared_sources = await db.apply_manual_speaker_updates(
        tid,
        draft_names={"1": "Иван", "3": "Анна"},
        draft_sources={"1": "manual", "3": "manual"},
        touched_speakers=["2"],
    )
    assert cleared_names == {"1": "Иван", "3": "Анна"}
    assert cleared_sources == {"1": "manual", "3": "manual"}


async def test_youtube_rows_excluded_from_assemblyai_balance_and_audio_stats(db):
    await db.add_user(1, "u1", "User One", status="approved")

    audio_id = await db.add_transcription(1, "call.ogg", "voice", 3600.0)
    await db.complete_transcription(audio_id, language="ru", speakers_count=2)

    yt_id = await db.add_transcription(1, "Long YouTube Talk", "youtube", 7200.0)
    await db.complete_transcription(yt_id, language="en", speakers_count=0)
    await db.save_raw_text(yt_id, "[00:00] Subtitle text")
    await db.save_formatted_text(yt_id, "Detailed summary")

    stats = await db.get_stats()
    assert stats["total_transcriptions"] == 1
    assert stats["total_duration"] == 3600.0
    assert stats["youtube_transcriptions"] == 1

    # Only the 1h audio recording deducts AssemblyAI credits ($0.17), NOT the 2h YouTube video
    balance = await db.get_balance(initial_balance=50.0, rate_per_hour=0.17)
    assert balance["hours_used"] == 1.0
    assert balance["spent"] == 0.17
    assert balance["remaining"] == 49.83

    # 180-day cleanup clears YouTube raw_text and formatted_text too
    async with aiosqlite.connect(db.db_path) as conn:
        await conn.execute(
            "UPDATE transcriptions SET created_at = datetime('now', '-185 days'), "
            "completed_at = datetime('now', '-181 days') WHERE id = ?",
            (yt_id,),
        )
        await conn.commit()

    assert await db.cleanup_old_raw_texts(180) == 1
    yt_row = await db.get_transcription(yt_id)
    assert yt_row["raw_text"] is None
    assert yt_row["formatted_text"] is None
