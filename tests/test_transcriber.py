"""Unit tests for transcription rendering, message splitting, and AssemblyAI REST client."""

from types import SimpleNamespace

import httpx
import pytest

import bot.services.transcriber as transcriber
from bot.services.transcriber import (
    TranscriptionResult,
    Utterance,
    apply_speaker_names,
    extract_speaker_snippet,
    format_transcription,
    split_message,
    transcribe_audio,
    validate_speaker_name,
)


def test_split_message_keeps_short_text_intact():
    text = "Short message"
    assert split_message(text, max_len=100) == [text]


def test_split_message_splits_on_newline_boundaries():
    text = "line1\nline2\nline3\nline4"
    parts = split_message(text, max_len=12)
    assert parts == ["line1\nline2", "line3\nline4"]
    assert all(len(part) <= 12 for part in parts)


def test_split_message_hard_splits_long_line_without_newlines():
    text = "a" * 25
    parts = split_message(text, max_len=10)
    assert parts == ["a" * 10, "a" * 10, "a" * 5]


def test_split_message_does_not_split_inside_html_entity():
    text = "12345678&amp;tail"
    parts = split_message(text, max_len=10)
    assert parts == ["12345678", "&amp;tail"]


def test_format_transcription_prefers_llm_text_and_localizes_russian():
    result = TranscriptionResult(
        text="raw fallback",
        language="ru",
        speakers_count=2,
    )
    output = format_transcription(
        result,
        file_name="call.ogg",
        duration_str="1:20",
        llm_text="Отформатированный текст",
        llm_model="openai/gpt-4o-mini:free",
    )

    assert "📝 Расшифровка аудио" in output
    assert "📁 Файл: call.ogg" in output
    assert "🌐 Язык: Русский" in output
    assert "🤖 Формат: gpt-4o-mini" in output
    assert "Отформатированный текст" in output
    assert "raw fallback" not in output


def test_format_transcription_renders_diarized_utterances_and_falls_back_to_en_ui():
    result = TranscriptionResult(
        text="raw text",
        utterances=[
            Utterance(speaker="A", text="Hallo!", start_ms=5000, end_ms=7000),
            Utterance(speaker="B", text="Guten Tag.", start_ms=65000, end_ms=68000),
        ],
        language="de",
        speakers_count=2,
    )
    output = format_transcription(result, file_name="clip.mp3", duration_str="1:08", llm_model="none")

    assert "📝 Transcription" in output
    assert "🌐 Language: Deutsch" in output
    assert "🤖 Model:" not in output
    assert "🔵 Speaker 1 [00:05]\nHallo!" in output
    assert "🟢 Speaker 2 [01:05]\nGuten Tag." in output


def _fake_http_response(status_code: int = 200, json_data: dict | None = None, text: str = ""):
    return SimpleNamespace(
        status_code=status_code,
        text=text,
        json=lambda: json_data if json_data is not None else {},
    )


async def test_transcribe_audio_requires_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("BOT_TOKEN", "tok")
    monkeypatch.setenv("ADMIN_ID", "1")
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)

    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF")

    with pytest.raises(RuntimeError, match="ASSEMBLYAI_API_KEY"):
        await transcribe_audio(str(wav))


async def _noop_sleep(_):
    return None


async def test_transcribe_audio_retries_upload_polls_and_maps_utterances(monkeypatch, tmp_path):
    monkeypatch.setenv("BOT_TOKEN", "tok")
    monkeypatch.setenv("ADMIN_ID", "1")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aai-test-key")
    monkeypatch.setattr(transcriber.asyncio, "sleep", _noop_sleep)
    monkeypatch.setattr(transcriber, "_UPLOAD_CHUNK_SIZE", 5)

    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF-audio-bytes")

    upload_attempts = 0
    transcript_payload = {}
    poll_statuses = iter(["queued", "processing", "completed"])

    async def fake_post(self, url, headers=None, content=None, json=None):
        nonlocal upload_attempts
        if url.endswith("/upload"):
            upload_attempts += 1
            assert not isinstance(content, (bytes, bytearray))
            chunks = [c async for c in content]
            assert len(chunks) >= 3  # exercises multi-chunk async streaming across retries
            assert b"".join(chunks) == b"RIFF-audio-bytes"
            assert headers["content-length"] == str(len(b"RIFF-audio-bytes"))
            if upload_attempts == 1:
                raise httpx.ConnectError("transient drop")
            return _fake_http_response(200, {"upload_url": "https://cdn.aai/audio.wav"})
        if url.endswith("/transcript"):
            transcript_payload.update(json)
            return _fake_http_response(200, {"id": "tr-123"})
        raise AssertionError(f"Unexpected POST URL: {url}")

    async def fake_get(self, url, headers=None):
        assert url.endswith("/transcript/tr-123")
        status = next(poll_statuses)
        if status != "completed":
            return _fake_http_response(200, {"status": status})
        return _fake_http_response(
            200,
            {
                "status": "completed",
                "text": "Hi there. Hello back.",
                "language_code": "en",
                "confidence": 0.96,
                "audio_duration": 42.5,
                "utterances": [
                    {"speaker": "A", "text": "Hi there.", "start": 0, "end": 1000},
                    {"speaker": "B", "text": "Hello back.", "start": 1200, "end": 2500},
                    {"speaker": "A", "text": "Great.", "start": 2600, "end": 3000},
                ],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    res = await transcribe_audio(str(wav))

    assert upload_attempts == 2
    assert transcript_payload == {
        "audio_url": "https://cdn.aai/audio.wav",
        "speech_models": ["universal-2"],
        "speaker_labels": True,
        "language_detection": True,
    }
    assert res.language == "en"
    assert res.speakers_count == 2
    assert res.audio_duration == 42.5
    assert len(res.utterances) == 3
    assert res.utterances[1].speaker == "B"


async def test_transcribe_audio_propagates_upload_exhaustion_and_error_status(monkeypatch, tmp_path):
    monkeypatch.setenv("BOT_TOKEN", "tok")
    monkeypatch.setenv("ADMIN_ID", "1")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aai-test-key")
    monkeypatch.setattr(transcriber.asyncio, "sleep", _noop_sleep)

    wav = tmp_path / "sample.wav"
    wav.write_bytes(b"RIFF")

    async def always_fail_upload(self, url, **kwargs):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx.AsyncClient, "post", always_fail_upload)
    with pytest.raises(RuntimeError, match="после 3 попыток"):
        await transcribe_audio(str(wav))

    async def ok_post(self, url, **kwargs):
        if url.endswith("/upload"):
            return _fake_http_response(200, {"upload_url": "https://cdn.aai/audio.wav"})
        return _fake_http_response(200, {"id": "tr-err"})

    async def err_poll(self, url, **kwargs):
        return _fake_http_response(200, {"status": "error", "error": "Unsupported audio"})

    monkeypatch.setattr(httpx.AsyncClient, "post", ok_post)
    monkeypatch.setattr(httpx.AsyncClient, "get", err_poll)

    with pytest.raises(RuntimeError, match="Unsupported audio"):
        await transcribe_audio(str(wav))


async def test_poll_transcript_reuses_client_and_retries_transient_errors(monkeypatch):
    monkeypatch.setattr(transcriber.asyncio, "sleep", _noop_sleep)

    client_inits = 0
    client_exits = 0
    orig_client = httpx.AsyncClient

    # Interleave 2 errors -> valid 'processing' -> 2 errors -> 'completed' with max_consecutive_errors=3
    responses = [
        httpx.ReadTimeout("blip"),
        _fake_http_response(502, text="Bad Gateway"),
        _fake_http_response(200, {"status": "processing"}),
        SimpleNamespace(
            status_code=200,
            text="not-json",
            json=lambda: (_ for _ in ()).throw(ValueError("invalid json")),
        ),
        _fake_http_response(429, text="Rate limited"),
        _fake_http_response(200, {"status": "completed", "text": "done"}),
    ]

    class _CountingAsyncClient:
        def __init__(self, *args, **kwargs):
            nonlocal client_inits
            client_inits += 1

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            nonlocal client_exits
            client_exits += 1
            return False

        async def get(self, url, headers=None):
            nxt = responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    monkeypatch.setattr(transcriber.httpx, "AsyncClient", _CountingAsyncClient)
    data = await transcriber._async_poll_transcript("key", "tr-1", max_consecutive_errors=3)
    assert data["text"] == "done"
    assert client_inits == 1
    assert client_exits == 1
    assert responses == []

    # Non-retriable 401 fails immediately without retrying and still closes client
    responses[:] = [_fake_http_response(401, text="Unauthorized")]
    with pytest.raises(RuntimeError, match="401"):
        await transcriber._async_poll_transcript("key", "tr-2", max_consecutive_errors=5)
    assert responses == []
    assert client_exits == 2

    # Exceeding max_consecutive_errors aborts only after all 3 attempts are consumed
    responses[:] = [_fake_http_response(503, text="down")] * 3
    with pytest.raises(RuntimeError, match="503"):
        await transcriber._async_poll_transcript("key", "tr-3", max_consecutive_errors=3)
    assert responses == []
    assert client_exits == 3

    monkeypatch.setattr(transcriber.httpx, "AsyncClient", orig_client)


async def test_transcribe_audio_normalizes_null_fields_for_silent_audio(monkeypatch, tmp_path):
    monkeypatch.setenv("BOT_TOKEN", "tok")
    monkeypatch.setenv("ADMIN_ID", "1")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aai-test-key")
    monkeypatch.setattr(transcriber.asyncio, "sleep", _noop_sleep)

    wav = tmp_path / "silent.wav"
    wav.write_bytes(b"RIFF0000")

    upload_statuses = iter([503, 200])
    create_statuses = iter([429, 200])

    async def fake_post(self, url, headers=None, content=None, json=None):
        if url.endswith("/upload"):
            assert b"".join([c async for c in content]) == b"RIFF0000"
            st = next(upload_statuses)
            return _fake_http_response(st, {"upload_url": "https://cdn.aai/s.wav"}, text="err")
        if url.endswith("/transcript"):
            st = next(create_statuses)
            return _fake_http_response(st, {"id": "tr-silent"}, text="rate")
        raise AssertionError(url)

    async def fake_get(self, url, headers=None):
        return _fake_http_response(
            200,
            {
                "status": "completed",
                "text": None,
                "utterances": None,
                "language_code": None,
                "confidence": None,
                "audio_duration": None,
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    res = await transcribe_audio(str(wav))
    assert res.text == ""
    assert res.utterances == []
    assert res.language == ""
    assert res.speakers_count == 0
    assert res.confidence == 0.0
    assert res.audio_duration == 0.0
    assert "📝 Transcription" in format_transcription(res, "silent.ogg", "0:05")


async def test_poll_transcript_raises_on_max_wait_timeout(monkeypatch):
    ticks = iter([0.0, 100.0])
    monkeypatch.setattr(transcriber.time, "monotonic", lambda: next(ticks, 100.0))

    with pytest.raises(RuntimeError, match="не завершилась"):
        await transcriber._async_poll_transcript("aai-key", "tr-slow", max_wait_seconds=60)


def test_apply_speaker_names_replaces_ru_en_respects_digit_boundary_and_html_mode():
    canonical = (
        "🔵 Спикер 1 [00:05]\nПривет!\n\n"
        "🟢 Спикер 2 [00:12]\nОтвет.\n\n"
        "🟢 Спикер 10 [01:00]\nДесятый участник.\n\n"
        "📌 Краткое содержание:\nСпикер 1 и Speaker 10 обсудили план."
    )
    names = {"1": "Иван <PM> & Co"}

    plain = apply_speaker_names(canonical, names, escape_html=False)
    assert "🔵 Иван <PM> & Co [00:05]" in plain
    assert "🟢 Спикер 2 [00:12]" in plain
    assert "🟢 Спикер 10 [01:00]" in plain
    assert "Иван <PM> & Co и Speaker 10 обсудили план." in plain

    html_out = apply_speaker_names(canonical, names, escape_html=True)
    assert "🔵 Иван &lt;PM&gt; &amp; Co [00:05]" in html_out
    assert "🟢 Спикер 10 [01:00]" in html_out


def test_apply_speaker_names_single_pass_avoids_chaining_and_backslash_errors():
    canonical = "🔵 Спикер 1 [00:00]\nA\n\n🟢 Спикер 2 [00:05]\nB"
    rendered = apply_speaker_names(canonical, {"1": "Спикер 2", "2": r"Мария \1"})
    assert "🔵 Спикер 2 [00:00]" in rendered
    assert r"🟢 Мария \1 [00:05]" in rendered


def test_apply_speaker_names_ignores_newlines_and_compound_words():
    text = "The speaker\n1. First item\nTurn down loudspeaker 1 please.\n🔵 Speaker 1 [00:00]\nHi"
    rendered = apply_speaker_names(text, {"1": "Иван"})
    assert "The speaker\n1. First item" in rendered
    assert "loudspeaker 1" in rendered
    assert "🔵 Иван [00:00]" in rendered


def test_extract_speaker_snippet_gets_first_utterance_and_truncates():
    raw_text = (
        "🔵 Спикер 1 [00:00]\nПервая фраза " + ("очень длинного текста " * 8) + "\n\n"
        "🟢 Speaker 2 [00:10]\nHello there!\n\n"
        "🔵 Спикер 1 [00:20]\nВторая реплика не должна попасть."
    )
    s1 = extract_speaker_snippet(raw_text, 1, max_len=50)
    assert s1 is not None
    assert s1.startswith("Первая фраза")
    assert s1.endswith("…")
    assert len(s1) <= 50

    assert extract_speaker_snippet(raw_text, 2, max_len=50) == "Hello there!"
    assert extract_speaker_snippet(raw_text, 3, max_len=50) is None


def test_validate_speaker_name_enforces_length_single_line_and_non_command():
    assert validate_speaker_name("  Иван Петров  ") == ("Иван Петров", None)
    assert validate_speaker_name("a" * 50) == ("a" * 50, None)

    for bad in ("", "   ", "Иван\nПетров", "Иван\rПетров", "x" * 51, "/cancel", None):
        cleaned, err = validate_speaker_name(bad)
        assert cleaned is None
        assert err is not None
