"""Unit tests for audio format classification, duration formatting, and cleanup."""

import pytest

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


async def test_extract_audio_unique_paths_protocol_whitelist_and_cleanup_on_failure(
    monkeypatch, tmp_path
):
    import asyncio
    import bot.services.audio as audio_mod

    monkeypatch.setattr(audio_mod, "TEMP_DIR", tmp_path)
    seen_cmds = []

    class _FakeProc:
        def __init__(self, returncode=0, stderr=b"", hang=False, output_file=None):
            self.returncode = None if hang else returncode
            self._final_rc = returncode
            self._stderr = stderr
            self._hang = hang
            self._output_file = output_file
            self.killed = False
            self.waited = False

        async def communicate(self):
            if self._output_file:
                tmp_path.joinpath(self._output_file).write_bytes(b"partial")
            if self._hang:
                await asyncio.sleep(10)
            self.returncode = self._final_rc
            return b"", self._stderr

        def kill(self):
            self.killed = True
            self.returncode = -9

        async def wait(self):
            self.waited = True
            return self.returncode

    # 1. Two calls for same input produce distinct uuid4 wav paths and pass -protocol_whitelist file BEFORE -i
    async def _ok_exec(*cmd, **kwargs):
        seen_cmds.append(cmd)
        return _FakeProc(returncode=0, output_file=cmd[-1])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _ok_exec)
    p1 = await audio_mod.extract_audio(str(tmp_path / "same.ogg"))
    p2 = await audio_mod.extract_audio(str(tmp_path / "same.ogg"))
    assert p1 != p2
    wl_idx = seen_cmds[0].index("-protocol_whitelist")
    assert seen_cmds[0][wl_idx + 1] == "file"
    assert wl_idx < seen_cmds[0].index("-i")

    # 2. Non-zero FFmpeg exit removes partial output file and handles non-UTF8 stderr
    failing_out = str(tmp_path / "partial_fail.wav")

    async def _fail_exec(*cmd, **kwargs):
        return _FakeProc(returncode=1, stderr=b"\xff\xfe bad codec", output_file=cmd[-1])

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fail_exec)
    with pytest.raises(RuntimeError, match="FFmpeg conversion failed"):
        await audio_mod.extract_audio(str(tmp_path / "bad.ogg"), output_path=failing_out)
    assert not tmp_path.joinpath("partial_fail.wav").exists()

    # 3. Timeout kills process and deletes partial file
    hanging_proc = _FakeProc(hang=True, output_file=str(tmp_path / "hung.wav"))

    async def _hang_exec(*cmd, **kwargs):
        return hanging_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _hang_exec)
    with pytest.raises(RuntimeError, match="timed out"):
        await audio_mod.extract_audio(
            str(tmp_path / "hang.ogg"),
            output_path=str(tmp_path / "hung.wav"),
            timeout_seconds=0.05,
        )
    assert hanging_proc.killed is True
    assert hanging_proc.waited is True
    assert not tmp_path.joinpath("hung.wav").exists()

    # 4. Cancellation kills+waits subprocess and removes partial WAV before re-raising CancelledError
    cancel_proc = _FakeProc(hang=True, output_file=str(tmp_path / "cancelled.wav"))

    async def _cancel_exec(*cmd, **kwargs):
        return cancel_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _cancel_exec)
    task = asyncio.create_task(
        audio_mod.extract_audio(
            str(tmp_path / "c.ogg"),
            output_path=str(tmp_path / "cancelled.wav"),
            timeout_seconds=10.0,
        )
    )
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancel_proc.killed is True
    assert cancel_proc.waited is True
    assert not tmp_path.joinpath("cancelled.wav").exists()


async def test_get_audio_duration_timeout_kills_ffprobe_and_returns_zero(monkeypatch, tmp_path):
    import asyncio
    import bot.services.audio as audio_mod

    killed = False
    waited = False

    class _HungProbe:
        returncode = None

        async def communicate(self):
            await asyncio.sleep(10)
            return b"", b""

        def kill(self):
            nonlocal killed
            killed = True
            self.returncode = -9

        async def wait(self):
            nonlocal waited
            waited = True
            return -9

    target_file = str(tmp_path / "x.ogg")

    async def _exec(*cmd, **kwargs):
        wl_idx = cmd.index("-protocol_whitelist")
        assert cmd[wl_idx + 1] == "file"
        assert wl_idx < cmd.index(target_file)
        return _HungProbe()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _exec)
    dur = await audio_mod.get_audio_duration(target_file, timeout_seconds=0.05)
    assert dur == 0.0
    assert killed is True
    assert waited is True
