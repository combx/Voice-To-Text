"""SQLite database layer using aiosqlite."""

import aiosqlite
import json
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).parent.parent.parent / "data" / "bot.db"

# Singleton instance
_db_instance: Optional["Database"] = None


def get_db() -> "Database":
    """Get the database singleton instance."""
    global _db_instance
    if _db_instance is None:
        _db_instance = Database()
    return _db_instance


class Database:
    """Async SQLite database wrapper."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path

    async def init(self) -> None:
        """Initialize database — create tables if not exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY,
                    username TEXT,
                    full_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    llm_mode TEXT NOT NULL DEFAULT 'paid',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS transcriptions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    file_name TEXT,
                    file_type TEXT,
                    duration_seconds REAL,
                    language TEXT,
                    speakers_count INTEGER,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    completed_at TIMESTAMP,
                    raw_text TEXT,
                    formatted_text TEXT,
                    speaker_names TEXT,
                    FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
            """)
            # Auto-migrate: add new columns if they don't exist
            for alter_sql in (
                "ALTER TABLE transcriptions ADD COLUMN raw_text TEXT",
                "ALTER TABLE transcriptions ADD COLUMN formatted_text TEXT",
                "ALTER TABLE transcriptions ADD COLUMN speaker_names TEXT",
                "ALTER TABLE users ADD COLUMN llm_mode TEXT NOT NULL DEFAULT 'paid'",
            ):
                try:
                    await db.execute(alter_sql)
                except aiosqlite.OperationalError:
                    pass
            
            await db.execute(
                "CREATE INDEX IF NOT EXISTS idx_transcriptions_status "
                "ON transcriptions (status)"
            )
            await db.commit()

    async def add_user(
        self,
        user_id: int,
        username: Optional[str],
        full_name: str,
        status: str = "pending",
        llm_mode: str = "paid",
    ) -> None:
        """Add a new user to the database."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR IGNORE INTO users (user_id, username, full_name, status, llm_mode) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, username, full_name, status, llm_mode),
            )
            await db.commit()

    async def get_user(self, user_id: int) -> Optional[dict]:
        """Get user by Telegram ID."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM users WHERE user_id = ?", (user_id,)
            ) as cursor:
                row = await cursor.fetchone()
                return dict(row) if row else None

    async def get_all_users(self) -> list[dict]:
        """Get all users."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM users ORDER BY created_at DESC"
            ) as cursor:
                rows = await cursor.fetchall()
                return [dict(row) for row in rows]

    async def update_user_status(self, user_id: int, status: str) -> None:
        """Update user authorization status."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE users SET status = ? WHERE user_id = ?",
                (status, user_id),
            )
            await db.commit()

    async def update_user_llm_mode(self, user_id: int, mode: str) -> None:
        """Update user LLM mode (paid or free)."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE users SET llm_mode = ? WHERE user_id = ?",
                (mode, user_id),
            )
            await db.commit()

    async def add_transcription(
        self,
        user_id: int,
        file_name: str,
        file_type: str,
        duration_seconds: float = 0,
    ) -> int:
        """Record a new transcription task. Returns the transcription ID."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "INSERT INTO transcriptions (user_id, file_name, file_type, duration_seconds, status) "
                "VALUES (?, ?, ?, ?, 'processing')",
                (user_id, file_name, file_type, duration_seconds),
            )
            await db.commit()
            return cursor.lastrowid

    async def complete_transcription(
        self,
        transcription_id: int,
        language: str = None,
        speakers_count: int = None,
    ) -> None:
        """Mark transcription as completed."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE transcriptions SET status = 'completed', "
                "language = ?, speakers_count = ?, "
                "completed_at = CURRENT_TIMESTAMP "
                "WHERE id = ?",
                (language, speakers_count, transcription_id),
            )
            await db.commit()

    async def fail_transcription(self, transcription_id: int) -> None:
        """Mark transcription as failed."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE transcriptions SET status = 'failed', "
                "completed_at = CURRENT_TIMESTAMP WHERE id = ?",
                (transcription_id,),
            )
            await db.commit()

    async def save_raw_text(self, transcription_id: int, text: str) -> None:
        """Save raw transcription text for later use (e.g., translation)."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE transcriptions SET raw_text = ? WHERE id = ?",
                (text, transcription_id),
            )
            await db.commit()

    async def get_raw_text(self, transcription_id: int) -> Optional[str]:
        """Get raw transcription text by ID."""
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT raw_text FROM transcriptions WHERE id = ?", (transcription_id,)
            ) as cursor:
                row = await cursor.fetchone()
                return row[0] if row else None

    async def save_formatted_text(self, transcription_id: int, text: str) -> None:
        """Save canonical rendered transcript text (before speaker substitution)."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE transcriptions SET formatted_text = ? WHERE id = ?",
                (text, transcription_id),
            )
            await db.commit()

    async def save_speaker_names(
        self, transcription_id: int, speaker_names: dict[str, str]
    ) -> None:
        """Persist raw speaker number -> display name mapping as JSON."""
        payload = json.dumps(speaker_names, ensure_ascii=False) if speaker_names else None
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE transcriptions SET speaker_names = ? WHERE id = ?",
                (payload, transcription_id),
            )
            await db.commit()

    async def get_transcription(self, transcription_id: int) -> Optional[dict]:
        """Get transcription metadata, stored texts, and parsed speaker_names dict."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM transcriptions WHERE id = ?", (transcription_id,)
            ) as cursor:
                row = await cursor.fetchone()
                if not row:
                    return None
                record = dict(row)

        raw_names = record.get("speaker_names")
        parsed_names: dict[str, str] = {}
        if isinstance(raw_names, str) and raw_names:
            try:
                decoded = json.loads(raw_names)
                if isinstance(decoded, dict):
                    parsed_names = {
                        str(k): str(v)
                        for k, v in decoded.items()
                        if isinstance(v, str) and v
                    }
            except json.JSONDecodeError:
                parsed_names = {}
        record["speaker_names"] = parsed_names
        return record

    async def cleanup_old_raw_texts(self, retention_days: int = 180) -> int:
        """Clear stored transcript text and speaker names older than retention_days.

        Keeping transcription rows intact preserves duration_seconds totals used by
        get_stats() and get_balance().
        """
        if retention_days < 1:
            raise ValueError("retention_days must be at least 1")

        modifier = f"-{retention_days} days"
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "UPDATE transcriptions "
                "SET raw_text = NULL, formatted_text = NULL, speaker_names = NULL "
                "WHERE (raw_text IS NOT NULL OR formatted_text IS NOT NULL OR speaker_names IS NOT NULL) "
                "AND COALESCE(completed_at, created_at) < datetime('now', ?)",
                (modifier,),
            )
            await db.commit()
            return cursor.rowcount

    async def get_stats(self) -> dict:
        """Get bot usage statistics."""
        async with aiosqlite.connect(self.db_path) as db:
            # User counts
            async with db.execute("SELECT COUNT(*) FROM users") as c:
                total_users = (await c.fetchone())[0]
            async with db.execute(
                "SELECT COUNT(*) FROM users WHERE status = 'approved'"
            ) as c:
                approved_users = (await c.fetchone())[0]
            async with db.execute(
                "SELECT COUNT(*) FROM users WHERE status = 'pending'"
            ) as c:
                pending_users = (await c.fetchone())[0]
            async with db.execute(
                "SELECT COUNT(*) FROM users WHERE status = 'rejected'"
            ) as c:
                rejected_users = (await c.fetchone())[0]

            # Transcription stats
            async with db.execute(
                "SELECT COUNT(*) FROM transcriptions WHERE status = 'completed'"
            ) as c:
                total_transcriptions = (await c.fetchone())[0]
            async with db.execute(
                "SELECT COALESCE(SUM(duration_seconds), 0) FROM transcriptions "
                "WHERE status = 'completed'"
            ) as c:
                total_duration = (await c.fetchone())[0]

            # Format duration
            hours = int(total_duration // 3600)
            minutes = int((total_duration % 3600) // 60)
            if hours > 0:
                duration_formatted = f"{hours}ч {minutes}мин"
            else:
                duration_formatted = f"{minutes}мин"

            return {
                "total_users": total_users,
                "approved_users": approved_users,
                "pending_users": pending_users,
                "rejected_users": rejected_users,
                "total_transcriptions": total_transcriptions,
                "total_duration": total_duration,
                "total_duration_formatted": duration_formatted,
            }

    async def get_balance(
        self,
        initial_balance: float = 50.0,
        rate_per_hour: float = 0.17,
    ) -> dict:
        """Calculate remaining AssemblyAI balance.
        
        Args:
            initial_balance: Starting balance in USD.
            rate_per_hour: Cost per hour ($0.15 universal-2 + $0.02 diarization).
        
        Returns:
            Dict with balance info: spent, remaining, hours_used, hours_remaining.
        """
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT COALESCE(SUM(duration_seconds), 0) FROM transcriptions "
                "WHERE status = 'completed'"
            ) as c:
                total_seconds = (await c.fetchone())[0]

        hours_used = total_seconds / 3600
        spent = hours_used * rate_per_hour
        remaining = max(0, initial_balance - spent)
        hours_remaining = remaining / rate_per_hour if rate_per_hour > 0 else 0

        return {
            "initial_balance": initial_balance,
            "spent": round(spent, 2),
            "remaining": round(remaining, 2),
            "hours_used": round(hours_used, 1),
            "hours_remaining": round(hours_remaining, 1),
        }
