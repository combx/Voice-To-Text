"""Audio extraction and conversion service using FFmpeg."""

import asyncio
import contextlib
import logging
import os
import tempfile
import uuid
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

FFMPEG_TIMEOUT_SECONDS = 300.0
FFPROBE_TIMEOUT_SECONDS = 30.0

# Supported input formats
AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma", ".opus", ".oga"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".3gp"}
ALL_MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

# Temporary directory for processing
TEMP_DIR = Path(tempfile.gettempdir()) / "voicetotext"
TEMP_DIR.mkdir(parents=True, exist_ok=True)


def is_supported_format(filename: str) -> bool:
    """Check if file extension is supported."""
    ext = Path(filename).suffix.lower()
    return ext in ALL_MEDIA_EXTENSIONS


def get_file_type(filename: str) -> str:
    """Determine file type from extension."""
    ext = Path(filename).suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    return "unknown"


async def _terminate_process(process: asyncio.subprocess.Process) -> None:
    """Kill and reap a subprocess cleanly after timeout or cancellation."""
    if process.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    with contextlib.suppress(Exception):
        await process.wait()


async def extract_audio(
    input_path: str,
    output_path: str = None,
    *,
    timeout_seconds: float = FFMPEG_TIMEOUT_SECONDS,
    max_duration_seconds: int | None = None,
) -> str:
    """Extract audio from media file and convert to WAV 16kHz mono.

    This format is optimal for speech recognition APIs.

    Args:
        input_path: Path to input media file.
        output_path: Optional path for output WAV file.
                     If not provided, generates a unique temp path.
        timeout_seconds: Maximum wall-clock seconds for FFmpeg conversion.
        max_duration_seconds: Optional duration cap (ffmpeg stops at cap + 1s so
                              oversized files can be detected without unbounded decoding).

    Returns:
        Path to the extracted WAV file.

    Raises:
        RuntimeError: If FFmpeg conversion fails or times out.
    """
    if output_path is None:
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        stem = Path(input_path).stem
        output_path = str(TEMP_DIR / f"{stem}_{uuid.uuid4().hex}.wav")

    cmd = [
        "ffmpeg",
        "-loglevel", "error",  # suppress warning spam
        "-protocol_whitelist", "file",
        "-i", input_path,
        "-map_metadata", "-1",   # strip input tags so WAV header stays minimal
        "-vn",                   # no video
        "-acodec", "pcm_s16le",  # 16-bit PCM
        "-ar", "16000",          # 16kHz sample rate (optimal for STT)
        "-ac", "1",              # mono
    ]
    if max_duration_seconds is not None and max_duration_seconds > 0:
        cmd.extend(["-t", str(int(max_duration_seconds) + 1)])
    cmd.extend(["-y", output_path])

    logger.info("Extracting audio: %s -> %s", input_path, output_path)

    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(), timeout=timeout_seconds
        )
    except asyncio.TimeoutError as e:
        await _terminate_process(process)
        cleanup_temp_file(output_path)
        logger.error("FFmpeg timed out after %.0fs for %s", timeout_seconds, input_path)
        raise RuntimeError("FFmpeg conversion timed out") from e
    except BaseException:
        await _terminate_process(process)
        cleanup_temp_file(output_path)
        raise

    if process.returncode != 0:
        cleanup_temp_file(output_path)
        error_msg = stderr.decode("utf-8", errors="replace").strip()
        logger.error("FFmpeg error: %s", error_msg)
        raise RuntimeError(f"FFmpeg conversion failed: {error_msg[:200]}")

    logger.info("Audio extracted successfully: %s", output_path)
    return output_path


async def get_audio_duration(
    file_path: str,
    *,
    timeout_seconds: float = FFPROBE_TIMEOUT_SECONDS,
) -> float:
    """Get duration of audio/video file in seconds using ffprobe.

    Returns:
        Duration in seconds, or 0.0 if unable to determine.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-protocol_whitelist", "file",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]

    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            process.communicate(), timeout=timeout_seconds
        )

        if process.returncode == 0:
            duration = float(stdout.decode("utf-8", errors="replace").strip())
            logger.info("File duration: %.1f seconds", duration)
            return duration
    except asyncio.TimeoutError:
        if process is not None:
            await _terminate_process(process)
        logger.warning("ffprobe timed out after %.0fs for %s", timeout_seconds, file_path)
    except (ValueError, OSError) as e:
        logger.warning("Could not determine file duration: %s", e)
    except BaseException:
        if process is not None:
            await _terminate_process(process)
        raise

    return 0.0


def format_duration(seconds: float) -> str:
    """Format duration in seconds to human-readable string (MM:SS or HH:MM:SS)."""
    total = int(seconds)
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60

    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def get_wav_duration(wav_path: str) -> float:
    """Compute exact duration (seconds) from parsed WAV fmt/data chunks via stdlib wave."""
    try:
        with wave.open(wav_path, "rb") as wav_file:
            rate = wav_file.getframerate()
            frames = wav_file.getnframes()
            if rate <= 0 or frames <= 0:
                return 0.0
            return frames / float(rate)
    except (OSError, wave.Error, EOFError):
        return 0.0


def cleanup_temp_dir(temp_dir: Path = TEMP_DIR) -> int:
    """Remove leftover temporary files from temp_dir (used on startup)."""
    removed = 0
    if not temp_dir.exists():
        return 0
    for entry in temp_dir.iterdir():
        try:
            if entry.is_file() or entry.is_symlink():
                entry.unlink()
                removed += 1
        except OSError as e:
            logger.warning("Failed to remove stale temp file %s: %s", entry, e)
    return removed


def cleanup_temp_file(file_path: str) -> None:
    """Remove temporary file if it exists."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.debug("Cleaned up temp file: %s", file_path)
    except OSError as e:
        logger.warning("Failed to clean up temp file %s: %s", file_path, e)
