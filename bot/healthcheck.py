"""Lightweight stdlib-only heartbeat healthcheck for Docker HEALTHCHECK."""

from __future__ import annotations

import time
from pathlib import Path

HEARTBEAT_FILE = Path("/tmp/bot_health")
HEARTBEAT_MAX_AGE_SECONDS = 90.0


def write_heartbeat(path: Path | None = None) -> None:
    """Update the container healthcheck heartbeat file timestamp."""
    target = HEARTBEAT_FILE if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{int(time.time())}\n", encoding="utf-8")


def is_heartbeat_healthy(
    path: Path | None = None,
    max_age_seconds: float | None = None,
    *,
    now: float | None = None,
) -> bool:
    """Return True if the heartbeat file exists and was updated within max_age_seconds."""
    target = HEARTBEAT_FILE if path is None else path
    limit = HEARTBEAT_MAX_AGE_SECONDS if max_age_seconds is None else max_age_seconds
    try:
        mtime = target.stat().st_mtime
    except OSError:
        return False
    current = time.time() if now is None else now
    age = current - mtime
    return -5.0 <= age <= limit


def main() -> int:
    return 0 if is_heartbeat_healthy() else 1


if __name__ == "__main__":
    raise SystemExit(main())
