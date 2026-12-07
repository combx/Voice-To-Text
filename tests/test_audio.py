"""Unit tests for audio format classification, duration formatting, and cleanup."""

from bot.services.audio import (
    cleanup_temp_file,
    format_duration,
    get_file_type,
    is_supported_format,
)


def test_is_supported_format_is_case_insensitive():
    assert is_supported_format("voice.OGG") is True
    assert is_supported_format("meeting.Mp4") is True
    assert is_supported_format("notes.pdf") is False
    assert is_supported_format("no_extension") is False


def test_get_file_type_distinguishes_audio_video_and_unknown():
    assert get_file_type("call.MP3") == "audio"
    assert get_file_type("screen.mkv") == "video"
    assert get_file_type("archive.zip") == "unknown"


def test_format_duration_formats_minutes_and_hours():
    assert format_duration(0) == "0:00"
    assert format_duration(65.9) == "1:05"
    assert format_duration(3661) == "1:01:01"


def test_cleanup_temp_file_deletes_existing_and_ignores_missing(tmp_path):
    target = tmp_path / "temp.wav"
    target.write_bytes(b"RIFF")

    cleanup_temp_file(str(target))
    assert not target.exists()

    # Calling again on missing file must not raise
    cleanup_temp_file(str(target))
