"""Offline unit and integration tests for YouTube subtitle extraction and processing."""

import asyncio
import datetime
import io
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import Chat, Message as TgMessage, Update, User

from bot.config import AppConfig, AssemblyAIConfig, BotConfig, Config, OpenRouterConfig
from bot.database.db import Database
from bot.handlers import admin, media, start, youtube as yt_handler
from bot.services import formatter, youtube as yt_service
from bot.services.formatter import ActionItemsResult, FormattedResult


def _make_config(admin_id: int = 999, openrouter_key: str = "or-test-key") -> Config:
    return Config(
        bot=BotConfig(token="123456:TESTTOKEN", admin_id=admin_id),
        assemblyai=AssemblyAIConfig(api_key="aai"),
        openrouter=OpenRouterConfig(api_key=openrouter_key, models=["m1:free", "m2:free"]),
        app=AppConfig(
            max_audio_duration=7200,
            max_file_size=20 * 1024 * 1024,
            log_level="INFO",
            assemblyai_initial_balance=50.0,
            assemblyai_rate_per_hour=0.17,
        ),
    )


def _make_bot():
    sent_messages = []
    sent_docs = []

    async def send_message(chat_id, text, reply_markup=None, **kwargs):
        msg = SimpleNamespace(
            chat=SimpleNamespace(id=chat_id),
            message_id=len(sent_messages) + 100,
            text=text,
            reply_markup=reply_markup,
            edit_text=AsyncMock(),
            delete=AsyncMock(),
        )
        sent_messages.append(msg)
        return msg

    async def send_document(chat_id, document, caption=None, **kwargs):
        path = Path(document.path)
        sent_docs.append(
            {
                "chat_id": chat_id,
                "filename": document.filename,
                "caption": caption,
                "content": path.read_text(encoding="utf-8") if path.exists() else None,
                "path": str(path),
            }
        )
        return SimpleNamespace(message_id=len(sent_docs) + 500)

    return SimpleNamespace(
        id=42,
        send_message=AsyncMock(side_effect=send_message),
        send_document=AsyncMock(side_effect=send_document),
        edit_message_reply_markup=AsyncMock(),
        sent_messages=sent_messages,
        sent_docs=sent_docs,
    )


def _make_message(user_id: int = 100, chat_id: int = 100, text: str = "", bot=None):
    bot = bot or _make_bot()

    async def answer(content, reply_markup=None, **kwargs):
        return await bot.send_message(chat_id, content, reply_markup=reply_markup)

    async def answer_document(document, caption=None, **kwargs):
        return await bot.send_document(chat_id, document, caption=caption)

    return SimpleNamespace(
        from_user=SimpleNamespace(id=user_id, username="u", full_name="User"),
        chat=SimpleNamespace(id=chat_id),
        text=text,
        bot=bot,
        answer=AsyncMock(side_effect=answer),
        answer_document=AsyncMock(side_effect=answer_document),
    )


def _make_callback(data: str, user_id: int = 100, chat_id: int = 100, bot=None):
    bot = bot or _make_bot()
    return SimpleNamespace(
        data=data,
        from_user=SimpleNamespace(id=user_id, username="u", full_name="User"),
        message=SimpleNamespace(chat=SimpleNamespace(id=chat_id), message_id=50),
        bot=bot,
        answer=AsyncMock(),
    )


def _button_callbacks(markup) -> list[tuple[str, str]]:
    if markup is None:
        return []
    return [
        (btn.text, btn.callback_data)
        for row in markup.inline_keyboard
        for btn in row
    ]


@pytest.fixture
async def test_db(tmp_path, monkeypatch):
    database = Database(tmp_path / "test.db")
    await database.init()
    await database.add_user(100, "owner", "Owner User", status="approved")
    monkeypatch.setattr("bot.database.db.get_db", lambda: database)
    monkeypatch.setattr("bot.services.auth.get_db", lambda: database)
    monkeypatch.setattr("bot.handlers.media.get_db", lambda: database)
    monkeypatch.setattr("bot.handlers.youtube.get_db", lambda: database)
    media._active_action_items_requests.clear()
    return database


@pytest.fixture(autouse=True)
def reset_formatter_env(monkeypatch):
    monkeypatch.setattr(formatter, "_cached_free_models", [])
    monkeypatch.setattr(formatter, "_cached_free_models_expires_at", None)
    monkeypatch.setenv("BOT_TOKEN", "123456:TESTTOKEN")
    monkeypatch.setenv("ADMIN_ID", "999")
    monkeypatch.setenv("ASSEMBLYAI_API_KEY", "aai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("OPENROUTER_MODELS", "m1:free,m2:free")


# ─── URL parsing & SSRF allowlist ───────────────────────────────────


@pytest.mark.parametrize(
    "text,expected_id",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("http://m.youtube.com/watch?v=abcDEF_1234&t=42s", "abcDEF_1234"),
        ("Look at https://youtu.be/dQw4w9WgXcQ?si=xyz.", "dQw4w9WgXcQ"),
        ("youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtube.com/shorts/shortID1234", "shortID1234"),
        ("https://www.youtube.com/live/liveVOD_123?feature=share", "liveVOD_123"),
        (
            "Channel https://youtube.com/@demo and first video https://youtu.be/firstVid123 then https://youtu.be/secondVid99",
            "firstVid123",
        ),
    ],
)
def test_parse_youtube_message_extracts_valid_video_ids(text, expected_id):
    res = yt_service.parse_youtube_message(text)
    assert res.has_youtube_link is True
    assert res.video_id == expected_id
    assert res.canonical_url == f"https://www.youtube.com/watch?v={expected_id}"


@pytest.mark.parametrize(
    "text",
    [
        "https://www.youtube.com/@somechannel",
        "https://www.youtube.com/playlist?list=PL123456",
        "https://www.youtube.com/channel/UC123456",
        "https://youtube.com/",
    ],
)
def test_parse_youtube_message_flags_channel_or_playlist_without_video_id(text):
    res = yt_service.parse_youtube_message(text)
    assert res.has_youtube_link is True
    assert res.video_id is None


@pytest.mark.parametrize(
    "text",
    [
        "Привет, это обычный текст",
        "https://evil-youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
        "https://user:pass@youtube.com/watch?v=dQw4w9WgXcQ",
        "https://vimeo.com/123456789",
        "evil-youtube.com/watch?v=dQw4w9WgXcQ",
        "sub.youtube.com/watch?v=dQw4w9WgXcQ",
        "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
        "user:pass@youtube.com/watch?v=dQw4w9WgXcQ",
        "notyoutube.com/watch?v=dQw4w9WgXcQ",
    ],
)
def test_parse_youtube_message_rejects_non_youtube_hosts_and_credentials(text):
    res = yt_service.parse_youtube_message(text)
    assert res.has_youtube_link is False
    assert res.video_id is None


# ─── Track selection, live_chat filtering, BCP-47, parsing & timestamps ──


def test_select_subtitle_track_ignores_live_chat_and_random_auto_translations():
    # VOD of a live stream: subtitles has ONLY live_chat, automatic_captions has ~150 languages + en-orig
    info_live_vod = {
        "language": None,
        "subtitles": {
            "live_chat": [{"ext": "json", "url": "https://www.youtube.com/live_chat"}],
            "fr": [{"ext": "srv1", "url": "https://www.youtube.com/api/timedtext?fmt=srv1"}],
        },
        "automatic_captions": {
            "ab": [{"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=ab"}],
            "af": [{"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=af"}],
            "en-orig": [
                {"ext": "vtt", "url": "https://www.youtube.com/api/timedtext?lang=en&fmt=vtt"},
                {"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=en&fmt=json3"},
            ],
        },
    }
    track = yt_service.select_subtitle_track(info_live_vod)
    assert track is not None
    assert track.language_code == "en"
    assert track.raw_lang_key == "en-orig"
    assert track.is_auto is True
    assert track.ext == "json3"

    # Manual original language beats auto-generated and other languages; BCP-47 normalized
    info_manual = {
        "language": "ru-RU",
        "subtitles": {
            "en-US": [{"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=en"}],
            "ru-RU": [{"ext": "vtt", "url": "https://www.youtube.com/api/timedtext?lang=ru"}],
        },
        "automatic_captions": {
            "ru-orig": [{"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=ru-auto"}],
        },
    }
    manual = yt_service.select_subtitle_track(info_manual)
    assert manual is not None
    assert manual.language_code == "ru"
    assert manual.is_auto is False
    assert manual.ext == "vtt"

    # Automatic captions with ONLY unrelated auto-translations (no -orig, no ru/en) -> None
    info_only_ab = {
        "language": None,
        "subtitles": {},
        "automatic_captions": {
            "ab": [{"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=ab"}],
        },
    }
    assert yt_service.select_subtitle_track(info_only_ab) is None

    # HLS m3u8_native manifest entries (manifest.googlevideo.com) are skipped in favor of real vtt
    info_m3u8 = {
        "language": "en",
        "subtitles": {},
        "automatic_captions": {
            "en": [
                {
                    "ext": "vtt",
                    "protocol": "m3u8_native",
                    "url": "https://manifest.googlevideo.com/api/manifest/hls_timedtext_playlist/foo",
                },
                {
                    "ext": "vtt",
                    "url": "https://www.youtube.com/api/timedtext?lang=en&fmt=vtt",
                },
            ]
        },
    }
    m3u8_track = yt_service.select_subtitle_track(info_m3u8)
    assert m3u8_track is not None
    assert m3u8_track.url == "https://www.youtube.com/api/timedtext?lang=en&fmt=vtt"


def test_parse_json3_vtt_and_periodic_timestamps():
    json3_payload = json.dumps(
        {
            "events": [
                {"tStartMs": 0, "segs": [{"utf8": "Привет &amp; добро пожаловать"}]},
                {"tStartMs": 1000, "segs": [{"utf8": "Привет & добро пожаловать в наш созвон"}]},
                {"tStartMs": 65000, "segs": [{"utf8": "Переходим к задачам"}]},
                {"tStartMs": 3665000, "segs": [{"utf8": "Финальный итог встречи"}]},
            ]
        }
    )
    cues = yt_service.parse_json3_subtitles(json3_payload)
    text, max_ts = yt_service.format_subtitle_paragraphs(cues, interval_seconds=60.0)
    assert max_ts == 3665.0
    assert "[00:00] Привет & добро пожаловать в наш созвон" in text
    assert "[01:05] Переходим к задачам" in text
    assert "[1:01:05] Финальный итог встречи" in text

    vtt_payload = (
        "WEBVTT\nKind: captions\nLanguage: en\n\n"
        "00:00:01.000 --> 00:00:03.000\n<c>Hello</c> world\n\n"
        "00:00:03.000 --> 00:00:05.000\nHello world\n\n"
        "00:01:10.000 --> 00:01:12.000\nNext section\n"
    )
    vtt_cues = yt_service.parse_vtt_subtitles(vtt_payload)
    vtt_text, vtt_max = yt_service.format_subtitle_paragraphs(vtt_cues, interval_seconds=60.0)
    assert vtt_max == 70.0
    assert "[00:01] Hello world" in vtt_text
    assert "[01:10] Next section" in vtt_text
    assert vtt_text.count("Hello world") == 1


def test_subtitle_parsing_preserves_escaped_angles_word_boundaries_and_rolling_vtt():
    # JSON3 strips actual tags before html.unescape so escaped <div> and comparisons survive
    json3_payload = json.dumps(
        {
            "events": [
                {"tStartMs": 0, "segs": [{"utf8": "<i>Code:</i> &lt;div&gt; and x &lt; 5 and y &gt; 3"}]},
                {"tStartMs": 2000, "segs": [{"utf8": "<" * 5000 + " safe"}]},
            ]
        }
    )
    cues = yt_service.parse_json3_subtitles(json3_payload)
    assert cues[0][1] == "Code: <div> and x < 5 and y > 3"
    assert cues[1][1].endswith("safe")

    # Word-boundary check: "Да" followed by "Давайте обсудим" must NOT split "Давайте"
    wb_text, _ = yt_service.format_subtitle_paragraphs(
        [(0.0, "Да"), (1.0, "Давайте обсудим")], interval_seconds=60.0
    )
    assert wb_text == "[00:00] Да Давайте обсудим"

    # 2-line rolling WebVTT with intermediate single-line cue: L1 -> L1 L2 -> L2 -> L2 L3
    rolling_with_mid, _ = yt_service.format_subtitle_paragraphs(
        [
            (0.0, "Первая строка"),
            (1.0, "Первая строка Вторая строка"),
            (2.0, "Вторая строка"),
            (3.0, "Вторая строка Третья строка"),
        ],
        interval_seconds=60.0,
    )
    assert rolling_with_mid == "[00:00] Первая строка Вторая строка Третья строка"

    # 2-line rolling WebVTT without intermediate single-line cue: L1 -> L1 L2 -> L2 L3
    rolling_direct, _ = yt_service.format_subtitle_paragraphs(
        [
            (0.0, "First line"),
            (1.0, "First line Second line"),
            (2.0, "Second line Third line"),
        ],
        interval_seconds=60.0,
    )
    assert rolling_direct == "[00:00] First line Second line Third line"


# ─── SSRF-safe subtitle HTTP downloader (real httpx.Client + MockTransport) ─


_REAL_HTTPX_CLIENT = httpx.Client


def _patch_httpx_transport(monkeypatch, handler):
    transport = httpx.MockTransport(handler)

    def _client_factory(*args, **kwargs):
        kwargs.pop("http2", None)
        kwargs["transport"] = transport
        return _REAL_HTTPX_CLIENT(*args, **kwargs)

    monkeypatch.setattr(yt_service.httpx, "Client", _client_factory)


def test_subtitle_downloader_ssrf_redirects_headers_size_cap_and_errors(monkeypatch):
    # 1. Disallowed initial host / non-HTTPS blocked before network
    called_urls: list[str] = []
    _patch_httpx_transport(
        monkeypatch,
        lambda req: (called_urls.append(str(req.url)), httpx.Response(200, content=b"ok"))[1],
    )
    with pytest.raises(yt_service.YouTubeFetchError):
        yt_service._sync_download_subtitle_track("http://www.youtube.com/api/timedtext")
    with pytest.raises(yt_service.YouTubeFetchError):
        yt_service._sync_download_subtitle_track("https://evilgooglevideo.com/sub")
    assert called_urls == []

    # 2. SSRF redirect to disallowed host is blocked (proves follow_redirects=False is active)
    seen_hosts: list[str] = []

    def redirect_to_evil(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})

    _patch_httpx_transport(monkeypatch, redirect_to_evil)
    with pytest.raises(yt_service.YouTubeFetchError):
        yt_service._sync_download_subtitle_track("https://www.youtube.com/api/timedtext?v=1")
    assert seen_hosts == ["www.youtube.com"]

    # 3. Valid redirect within allowlist succeeds + User-Agent / headers forwarded, Host stripped
    recorded_requests: list[httpx.Request] = []

    def valid_redirect(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(request)
        if len(recorded_requests) == 1:
            return httpx.Response(
                302, headers={"Location": "https://rr1.googlevideo.com/timedtext?x=1"}
            )
        return httpx.Response(
            200,
            content=b'{"events": []}',
            headers={"Content-Type": "application/json"},
        )

    _patch_httpx_transport(monkeypatch, valid_redirect)
    payload = yt_service._sync_download_subtitle_track(
        "https://www.youtube.com/api/timedtext",
        http_headers={"Accept-Language": "ru-RU", "Host": "evil.example"},
    )
    assert payload == '{"events": []}'
    assert len(recorded_requests) == 2
    assert recorded_requests[0].headers["user-agent"] == yt_service.DEFAULT_USER_AGENT
    assert recorded_requests[0].headers["accept-language"] == "ru-RU"
    assert recorded_requests[0].headers["host"] == "www.youtube.com"
    assert recorded_requests[1].headers["host"] == "rr1.googlevideo.com"

    # 4. >3 redirects rejected
    _patch_httpx_transport(
        monkeypatch,
        lambda req: httpx.Response(
            302, headers={"Location": "https://www.youtube.com/api/timedtext?loop=1"}
        ),
    )
    with pytest.raises(yt_service.YouTubeFetchError):
        yt_service._sync_download_subtitle_track("https://www.youtube.com/api/timedtext")

    # 5. Size > 5 MiB rejected
    _patch_httpx_transport(
        monkeypatch,
        lambda req: httpx.Response(
            200,
            content=b"x" * (yt_service.MAX_SUBTITLE_BYTES + 1),
            headers={"Content-Type": "text/vtt"},
        ),
    )
    with pytest.raises(yt_service.YouTubeFetchError):
        yt_service._sync_download_subtitle_track("https://www.youtube.com/api/timedtext")

    # 6. HTTP 429, empty HTTP 200 (soft-block), and HTML HTTP 200 raise YouTubeFetchError
    for status, body, ctype in [
        (429, b"Too Many Requests", "text/plain"),
        (200, b"", "application/json"),
        (200, b"   \n  ", "text/vtt"),
        (200, b"<!DOCTYPE html><html>Consent</html>", "text/html; charset=utf-8"),
    ]:
        _patch_httpx_transport(
            monkeypatch,
            lambda req, s=status, b=body, c=ctype: httpx.Response(
                s, content=b, headers={"Content-Type": c}
            ),
        )
        with pytest.raises(yt_service.YouTubeFetchError):
            yt_service._sync_download_subtitle_track("https://www.youtube.com/api/timedtext")

    # 7. httpx transport timeouts and connection errors are mapped to YouTubeFetchError
    def raise_read_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    _patch_httpx_transport(monkeypatch, raise_read_timeout)
    with pytest.raises(yt_service.YouTubeFetchError):
        yt_service._sync_download_subtitle_track("https://www.youtube.com/api/timedtext")

    def raise_connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection reset", request=req)

    _patch_httpx_transport(monkeypatch, raise_connect_error)
    with pytest.raises(yt_service.YouTubeFetchError):
        yt_service._sync_download_subtitle_track("https://www.youtube.com/api/timedtext")


def test_sync_extract_youtube_info_options_and_download_error_classification(monkeypatch, tmp_path):
    class _FakeDownloadError(Exception):
        pass

    captured: dict = {}

    def _install_fake_ytdlp(extract_behavior):
        fake_utils = ModuleType("yt_dlp.utils")
        fake_utils.DownloadError = _FakeDownloadError
        fake_ytdlp = ModuleType("yt_dlp")
        fake_ytdlp.utils = fake_utils

        class _FakeYDL:
            def __init__(self, opts):
                captured["opts"] = opts

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, url, download=True):
                captured["url"] = url
                captured["download"] = download
                return extract_behavior(url, captured["opts"])

        fake_ytdlp.YoutubeDL = _FakeYDL
        monkeypatch.setitem(sys.modules, "yt_dlp", fake_ytdlp)
        monkeypatch.setitem(sys.modules, "yt_dlp.utils", fake_utils)

    # 1. Success verifies no-download options & download=False
    _install_fake_ytdlp(lambda url, opts: {"title": "OK", "duration": 120})
    info = yt_service._sync_extract_youtube_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert info["title"] == "OK"
    assert captured["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert captured["download"] is False
    assert captured["opts"]["skip_download"] is True
    assert captured["opts"]["ignore_no_formats_error"] is True
    assert captured["opts"]["check_formats"] is False
    assert captured["opts"]["noplaylist"] is True
    assert "cookiefile" not in captured["opts"]

    # 1b. Optional cookies_file is loaded into an in-memory StringIO buffer (safe with :ro mounts)
    cookies_path = tmp_path / "cookies.txt"
    cookies_path.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tk\tv\n", encoding="utf-8")
    _install_fake_ytdlp(lambda url, opts: {"title": "With Cookies", "duration": 60})
    yt_service._sync_extract_youtube_info(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ", cookies_file=str(cookies_path)
    )
    assert isinstance(captured["opts"]["cookiefile"], io.StringIO)
    assert ".youtube.com" in captured["opts"]["cookiefile"].getvalue()

    # Missing cookies_file path logs warning and omits cookiefile without crashing
    _install_fake_ytdlp(lambda url, opts: {"title": "Fallback", "duration": 60})
    yt_service._sync_extract_youtube_info(
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ", cookies_file=str(tmp_path / "missing.txt")
    )
    assert "cookiefile" not in captured["opts"]

    # 1c. Downgraded LOGIN_REQUIRED / bot-check warning with empty captions raises YouTubeFetchError
    def _bot_blocked(url, opts):
        opts["logger"].warning("[youtube] Sign in to confirm you're not a bot.")
        return {"title": "Blocked", "subtitles": {}, "automatic_captions": {}}

    _install_fake_ytdlp(_bot_blocked)
    with pytest.raises(yt_service.YouTubeFetchError):
        yt_service._sync_extract_youtube_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    # 2. DownloadError classification
    for err_msg, expected_exc in [
        ("This live event will begin in 2 hours", yt_service.YouTubeLiveStreamError),
        ("Video unavailable. Private video", yt_service.YouTubeVideoUnavailableError),
        ("Sign in to confirm your age", yt_service.YouTubeVideoUnavailableError),
        ("HTTP Error 429: Too Many Requests", yt_service.YouTubeFetchError),
    ]:
        def _boom(url, opts, m=err_msg):
            raise _FakeDownloadError(m)

        _install_fake_ytdlp(_boom)
        with pytest.raises(expected_exc):
            yt_service._sync_extract_youtube_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ")


# ─── Metadata checks: is_live, >2h, duration is None, errors ────────


async def test_fetch_youtube_subtitles_checks_live_duration_none_and_empty(monkeypatch):
    # Active live stream rejected before subtitle download
    monkeypatch.setattr(
        yt_service,
        "_sync_extract_youtube_info",
        lambda url: {"title": "Live", "is_live": True, "duration": 0},
    )
    with pytest.raises(yt_service.YouTubeLiveStreamError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ")

    # Upcoming premiere rejected
    monkeypatch.setattr(
        yt_service,
        "_sync_extract_youtube_info",
        lambda url: {"title": "Premiere", "live_status": "is_upcoming"},
    )
    with pytest.raises(yt_service.YouTubeLiveStreamError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ")

    # > 2 hours rejected before download
    download_spy = AsyncMock()
    monkeypatch.setattr(yt_service, "_sync_download_subtitle_track", download_spy)
    monkeypatch.setattr(
        yt_service,
        "_sync_extract_youtube_info",
        lambda url: {"title": "Too long", "duration": 7201},
    )
    with pytest.raises(yt_service.YouTubeDurationExceededError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ", max_duration_seconds=7200)
    assert download_spy.call_count == 0

    # duration is None -> falls back to max parsed subtitle timestamp (>7200 rejected!)
    monkeypatch.setattr(
        yt_service,
        "_sync_extract_youtube_info",
        lambda url: {
            "title": "Fresh VOD",
            "duration": None,
            "language": "en",
            "subtitles": {
                "en": [{"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=en"}]
            },
        },
    )
    monkeypatch.setattr(
        yt_service,
        "_sync_download_subtitle_track",
        lambda url, headers=None: json.dumps(
            {"events": [{"tStartMs": 7300 * 1000, "segs": [{"utf8": "Late cue"}]}]}
        ),
    )
    with pytest.raises(yt_service.YouTubeDurationExceededError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ", max_duration_seconds=7200)

    # duration is None and max_ts <= 7200 succeeds with duration_seconds=max_ts and canonical URL
    seen_extract_urls: list[str] = []

    def _capture_extract(url: str) -> dict:
        seen_extract_urls.append(url)
        return {
            "title": "Fresh VOD",
            "duration": None,
            "language": "en",
            "subtitles": {
                "en": [{"ext": "json3", "url": "https://www.youtube.com/api/timedtext?lang=en"}]
            },
        }

    monkeypatch.setattr(yt_service, "_sync_extract_youtube_info", _capture_extract)
    monkeypatch.setattr(
        yt_service,
        "_sync_download_subtitle_track",
        lambda url, headers=None: json.dumps(
            {"events": [{"tStartMs": 120 * 1000, "segs": [{"utf8": "Hello from VOD"}]}]}
        ),
    )
    res = await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ", max_duration_seconds=7200)
    assert seen_extract_urls == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
    assert res.duration_seconds == 120.0
    assert res.language == "en"
    assert "[02:00] Hello from VOD" in res.text

    # No tracks in metadata -> YouTubeNoSubtitlesError
    monkeypatch.setattr(
        yt_service,
        "_sync_extract_youtube_info",
        lambda url: {"title": "Silent", "duration": 60, "subtitles": {}, "automatic_captions": {}},
    )
    with pytest.raises(yt_service.YouTubeNoSubtitlesError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ")

    # Valid empty JSON3 events -> YouTubeNoSubtitlesError
    monkeypatch.setattr(yt_service, "_sync_extract_youtube_info", _capture_extract)
    monkeypatch.setattr(
        yt_service,
        "_sync_download_subtitle_track",
        lambda url, headers=None: '{"events": []}',
    )
    with pytest.raises(yt_service.YouTubeNoSubtitlesError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ")

    # Header-only VTT -> YouTubeNoSubtitlesError
    monkeypatch.setattr(
        yt_service,
        "_sync_extract_youtube_info",
        lambda url: {
            "title": "Empty VTT",
            "duration": 60,
            "subtitles": {
                "en": [{"ext": "vtt", "url": "https://www.youtube.com/api/timedtext?fmt=vtt"}]
            },
        },
    )
    monkeypatch.setattr(
        yt_service,
        "_sync_download_subtitle_track",
        lambda url, headers=None: "WEBVTT\n\n",
    )
    with pytest.raises(yt_service.YouTubeNoSubtitlesError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ")

    # asyncio.TimeoutError during metadata or subtitle download -> YouTubeFetchError
    async def _timeout_wait_for(coro, timeout=None):
        coro.close()
        raise asyncio.TimeoutError()

    monkeypatch.setattr(yt_service.asyncio, "wait_for", _timeout_wait_for)
    with pytest.raises(yt_service.YouTubeFetchError):
        await yt_service.fetch_youtube_subtitles("dQw4w9WgXcQ")


# ─── OpenRouter YouTube summary & translate contracts ───────────────


async def test_summarize_and_translate_youtube_openrouter_contracts(monkeypatch):
    sent = []
    responses = [
        # 1) HTTP 400 (context too small on first model) -> fallback to m2:free
        (400, "context length exceeded", {}),
        # 2) Concise detailed summary much shorter than 10k-char input (no verbatim guard!)
        (200, "", {"choices": [{"message": {"content": "• Ключевой вывод 1\n• Ключевой вывод 2"}}]}),
    ]

    def fake_post(self, url, headers=None, json=None):
        sent.append(json)
        status, text, payload = responses.pop(0)
        return SimpleNamespace(status_code=status, text=text, json=lambda p=payload: p)

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    long_subs = "[00:00] " + ("Длинный текст субтитров созвона. " * 350)
    summary_res = await formatter.summarize_youtube_subtitles(
        long_subs,
        title="Weekly Sync <Q4>",
        language="ru",
        detailed_only=True,
        mode="free",
        models=["m1:free", "m2:free"],
    )
    assert summary_res.error == ""
    assert summary_res.model_used == "m2:free"
    assert "Ключевой вывод 1" in summary_res.formatted_text
    assert sent[0]["max_tokens"] == 4096
    prompt = sent[0]["messages"][0]["content"]
    assert "<video_title_" in prompt and "<transcript_" in prompt

    # detailed_only=False uses short summary template and max_tokens=2048
    short_sent = []
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, headers=None, json=None: (
            short_sent.append(json),
            SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {"choices": [{"message": {"content": "Короткое резюме ролика."}}]},
            ),
        )[1],
    )
    short_res = await formatter.summarize_youtube_subtitles(
        "[00:00] Короткий текст.",
        title="Clip",
        language="ru",
        detailed_only=False,
        mode="free",
        models=["m1:free"],
    )
    assert short_res.error == ""
    assert short_sent[0]["max_tokens"] == 2048
    assert "1-4 sentence summary" in short_sent[0]["messages"][0]["content"]

    # All models failing -> clean error FormattedResult
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, headers=None, json=None: SimpleNamespace(
            status_code=503, text="upstream down", json=lambda: {}
        ),
    )
    fail_res = await formatter.summarize_youtube_subtitles(
        "[00:00] Text", language="en", models=["m1:free", "m2:free"]
    )
    assert fail_res.formatted_text == ""
    assert fail_res.model_used == "none"
    assert "Все модели недоступны" in fail_res.error

    # Degenerate 1-char summary output is rejected and falls back; oversized input is bounded
    cap_prompts = []
    cap_responses = [
        (200, "", {"choices": [{"finish_reason": "stop", "message": {"content": "."}}]}),
        (
            200,
            "",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "<think>Drafting</think>\n• Основная мысль видео и выводы."
                        },
                    }
                ]
            },
        ),
    ]
    monkeypatch.setattr(formatter, "MAX_YOUTUBE_LLM_CHARS", 500)
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, headers=None, json=None: (
            cap_prompts.append(json["messages"][0]["content"]),
            (lambda s, t, p: SimpleNamespace(status_code=s, text=t, json=lambda: p))(
                *cap_responses.pop(0)
            ),
        )[1],
    )
    giant_subs = "[00:00] Начало видео. " + ("Очень длинный блок субтитров. " * 40) + " [59:00] Финал видео."
    bounded_res = await formatter.summarize_youtube_subtitles(
        giant_subs, title="Long Talk", language="ru", models=["m1:free", "m2:free"]
    )
    assert bounded_res.error == ""
    assert bounded_res.model_used == "m2:free"
    assert "<think>" not in bounded_res.formatted_text
    assert "[...]" in cap_prompts[0]
    assert "Начало видео." in cap_prompts[0] and "Финал видео." in cap_prompts[0]

    # Empty OPENROUTER_API_KEY returns error immediately without HTTP call
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    no_key_sum = await formatter.summarize_youtube_subtitles("[00:00] Text", models=["m1:free"])
    no_key_tr = await formatter.translate_youtube_text("Some text", models=["m1:free"])
    assert no_key_sum.error == "API key not configured"
    assert no_key_tr.error == "API key not configured"
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    # translate_youtube_text enforces >= 40% length guard, rejects finish_reason=length, and uses <text_...> XML delimiters
    t_sent = []
    t_responses = [
        (
            200,
            "",
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": "• Подробный перевод первого пункта, оборванный на середине"
                        },
                    }
                ]
            },
        ),
        (200, "", {"choices": [{"finish_reason": "stop", "message": {"content": "Too short"}}]}),
        (
            200,
            "",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "• Подробный перевод первого пункта\n• Подробный перевод второго пункта"
                        }
                    }
                ]
            },
        ),
    ]

    def fake_t_post(self, url, headers=None, json=None):
        t_sent.append(json)
        status, text, payload = t_responses.pop(0)
        return SimpleNamespace(status_code=status, text=text, json=lambda p=payload: p)

    monkeypatch.setattr(httpx.Client, "post", fake_t_post)
    tr_res = await formatter.translate_youtube_text(
        "• Detailed first point of the meeting summary\n• Detailed second point of the summary",
        mode="free",
        models=["m1:free", "m2:free", "m3:free"],
    )
    assert tr_res.error == ""
    assert tr_res.model_used == "m3:free"
    assert len(t_sent) == 3
    assert "<text_" in t_sent[0]["messages"][0]["content"]

    # asyncio.TimeoutError on summarize and translate returns clean Russian timeout error
    async def _raise_timeout(coro, timeout=None):
        coro.close()
        raise asyncio.TimeoutError()

    monkeypatch.setattr(formatter.asyncio, "wait_for", _raise_timeout)
    t_sum = await formatter.summarize_youtube_subtitles("[00:00] Text", models=["m1:free"])
    t_tr = await formatter.translate_youtube_text("Text to translate", models=["m1:free"])
    assert "время ожидания" in t_sum.error
    assert "время ожидания" in t_tr.error


# ─── End-to-end handler delivery (Variant B), degradation & errors ──


async def test_youtube_handler_long_short_degradation_and_errors(test_db, monkeypatch, tmp_path):
    monkeypatch.setattr(yt_handler, "TEMP_DIR", tmp_path)
    cfg = _make_config()

    # 0. Unauthorized user is rejected with zero fetch calls and zero DB rows
    fetch_spy = AsyncMock()
    monkeypatch.setattr(yt_handler, "fetch_youtube_subtitles", fetch_spy)
    bot_unauth = _make_bot()
    await yt_handler.handle_youtube_link(
        _make_message(user_id=777, text="https://youtu.be/dQw4w9WgXcQ", bot=bot_unauth),
        None,
        config=cfg,
    )
    assert fetch_spy.await_count == 0
    assert await test_db.get_transcription(1) is None
    assert "нужен доступ" in bot_unauth.sent_messages[-1].text

    # 1. Channel link without video ID -> helpful hint, zero network calls
    bot = _make_bot()
    await yt_handler.handle_youtube_link(
        _make_message(user_id=100, text="https://www.youtube.com/@channel", bot=bot),
        None,
        config=cfg,
    )
    assert fetch_spy.await_count == 0
    assert "конкретное видео" in bot.sent_messages[-1].text

    # 2. Private/unavailable & soft-block errors return clean Russian messages without cookies mention
    for exc, expected_substr in [
        (yt_service.YouTubeVideoUnavailableError("Sign in to confirm your age"), "приватное"),
        (yt_service.YouTubeFetchError("Empty HTTP 200"), "Попробуйте позже"),
        (yt_service.YouTubeNoSubtitlesError("empty"), "нет доступных субтитров"),
        (yt_service.YouTubeLiveStreamError("live"), "трансляции"),
        (yt_service.YouTubeDurationExceededError(8000, 7200), "слишком длинное"),
    ]:
        monkeypatch.setattr(yt_handler, "fetch_youtube_subtitles", AsyncMock(side_effect=exc))
        bot_err = _make_bot()
        await yt_handler.handle_youtube_link(
            _make_message(user_id=100, text="https://youtu.be/dQw4w9WgXcQ", bot=bot_err),
            None,
            config=cfg,
        )
        reply = bot_err.sent_messages[-1].text
        assert expected_substr in reply
        assert "cookies" not in reply.lower()

    # 3. Long (>4000) English video with LLM success -> summary in chat + .txt (sanitized) + both buttons
    long_text = "[00:00] " + ("English engineering talk about scaling systems. " * 110)
    unsafe_title = 'System Design: <Part 1> / Q4? | "Deep Dive" ' + ("x" * 90)
    monkeypatch.setattr(
        yt_handler,
        "fetch_youtube_subtitles",
        AsyncMock(
            return_value=yt_service.YouTubeSubtitleResult(
                video_id="dQw4w9WgXcQ",
                title=unsafe_title,
                duration_seconds=1800.0,
                language="en",
                text=long_text,
            )
        ),
    )
    monkeypatch.setattr(
        yt_handler,
        "get_openrouter_balance",
        AsyncMock(return_value={"remaining": 9.5}),
    )
    sum_long_spy = AsyncMock(
        return_value=FormattedResult(
            formatted_text="• Key point <1> & scaling\n• Key point 2",
            model_used="openai/gpt-4o-mini",
        )
    )
    monkeypatch.setattr(yt_handler, "summarize_youtube_subtitles", sum_long_spy)
    bot_long = _make_bot()
    await yt_handler.handle_youtube_link(
        _make_message(user_id=100, text="https://youtu.be/dQw4w9WgXcQ", bot=bot_long),
        None,
        config=cfg,
    )
    assert sum_long_spy.await_args.kwargs["detailed_only"] is True
    row_long = await test_db.get_transcription(1)
    assert row_long["file_type"] == "youtube"
    assert row_long["speakers_count"] == 0
    assert row_long["raw_text"] == long_text
    assert row_long["formatted_text"] == "• Key point <1> & scaling\n• Key point 2"
    assert "&lt;Part 1&gt;" in bot_long.sent_messages[-1].text
    assert "&lt;1&gt; &amp; scaling" in bot_long.sent_messages[-1].text
    assert _button_callbacks(bot_long.sent_messages[-1].reply_markup) == [
        ("📋 Решения и задачи", "action_items:1"),
        ("🇷🇺 Перевести на русский", "translate_1"),
    ]
    assert len(bot_long.sent_docs) == 1
    doc_name = bot_long.sent_docs[0]["filename"]
    assert doc_name.endswith("_субтитры.txt")
    assert len(doc_name.removesuffix("_субтитры.txt")) <= 80
    for bad_ch in '/\\:*?"<>|':
        assert bad_ch not in doc_name
    assert bot_long.sent_docs[0]["content"] == long_text
    assert not Path(bot_long.sent_docs[0]["path"]).exists()

    # 4. Long (>4000) English video with OpenRouter failure -> formatted_text NULL, .txt attached, NO translate button
    monkeypatch.setattr(
        yt_handler,
        "summarize_youtube_subtitles",
        AsyncMock(return_value=FormattedResult(formatted_text="", model_used="none", error="Timeout")),
    )
    bot_deg = _make_bot()
    await yt_handler.handle_youtube_link(
        _make_message(user_id=100, text="https://youtu.be/dQw4w9WgXcQ", bot=bot_deg),
        None,
        config=cfg,
    )
    row_deg = await test_db.get_transcription(2)
    assert row_deg["formatted_text"] is None
    assert "Не удалось создать саммари" in bot_deg.sent_messages[-1].text
    assert _button_callbacks(bot_deg.sent_messages[-1].reply_markup) == [
        ("📋 Решения и задачи", "action_items:2"),
    ]
    assert len(bot_deg.sent_docs) == 1

    # 5. Short (<=4000) English video with OpenRouter success -> summary + text in chat, NO .txt
    short_text = "[00:00] Quick update on tomorrow's launch."
    monkeypatch.setattr(
        yt_handler,
        "fetch_youtube_subtitles",
        AsyncMock(
            return_value=yt_service.YouTubeSubtitleResult(
                video_id="shortID1234",
                title="Short Clip",
                duration_seconds=45.0,
                language="en",
                text=short_text,
            )
        ),
    )
    sum_short_spy = AsyncMock(
        return_value=FormattedResult(
            formatted_text="Brief launch update.",
            model_used="openai/gpt-4o-mini",
        )
    )
    monkeypatch.setattr(yt_handler, "summarize_youtube_subtitles", sum_short_spy)
    bot_short = _make_bot()
    await yt_handler.handle_youtube_link(
        _make_message(user_id=100, text="https://youtube.com/shorts/shortID1234", bot=bot_short),
        None,
        config=cfg,
    )
    assert sum_short_spy.await_args.kwargs["detailed_only"] is False
    row_short = await test_db.get_transcription(3)
    assert row_short["formatted_text"] == f"📌 Summary:\nBrief launch update.\n\n{short_text}"
    assert len(bot_short.sent_docs) == 0
    assert "Brief launch update." in bot_short.sent_messages[-1].text
    assert short_text in bot_short.sent_messages[-1].text
    assert _button_callbacks(bot_short.sent_messages[-1].reply_markup) == [
        ("📋 Решения и задачи", "action_items:3"),
        ("🇷🇺 Перевести на русский", "translate_3"),
    ]

    # 5b. Russian video omits the translate button
    monkeypatch.setattr(
        yt_handler,
        "fetch_youtube_subtitles",
        AsyncMock(
            return_value=yt_service.YouTubeSubtitleResult(
                video_id="shortRU1234",
                title="Русский ролик",
                duration_seconds=30.0,
                language="ru",
                text="[00:00] Короткий русский текст.",
            )
        ),
    )
    bot_ru = _make_bot()
    await yt_handler.handle_youtube_link(
        _make_message(user_id=100, text="https://youtu.be/shortRU1234", bot=bot_ru),
        None,
        config=cfg,
    )
    assert _button_callbacks(bot_ru.sent_messages[-1].reply_markup) == [
        ("📋 Решения и задачи", "action_items:4"),
    ]

    # 6. Short (<=4000) English video with OpenRouter failure -> cleaned text in chat (no .txt), translate button kept
    monkeypatch.setattr(
        yt_handler,
        "fetch_youtube_subtitles",
        AsyncMock(
            return_value=yt_service.YouTubeSubtitleResult(
                video_id="shortID1234",
                title="Short Clip",
                duration_seconds=45.0,
                language="en",
                text=short_text,
            )
        ),
    )
    monkeypatch.setattr(
        yt_handler,
        "summarize_youtube_subtitles",
        AsyncMock(return_value=FormattedResult(formatted_text="", model_used="none", error="No key")),
    )
    bot_short_deg = _make_bot()
    await yt_handler.handle_youtube_link(
        _make_message(user_id=100, text="https://youtube.com/shorts/shortID1234", bot=bot_short_deg),
        None,
        config=cfg,
    )
    assert len(bot_short_deg.sent_docs) == 0
    assert short_text in bot_short_deg.sent_messages[-1].text
    assert _button_callbacks(bot_short_deg.sent_messages[-1].reply_markup) == [
        ("📋 Решения и задачи", "action_items:5"),
        ("🇷🇺 Перевести на русский", "translate_5"),
    ]


# ─── Callbacks on YouTube rows: translate & action_items ────────────


async def test_translate_and_action_items_callbacks_for_youtube_rows(
    test_db, monkeypatch, tmp_path
):
    monkeypatch.setattr(media, "TEMP_DIR", tmp_path)
    cfg = _make_config()

    # 1. Long YouTube row with formatted_text -> translates formatted_text (NOT raw_text)
    tid_long = await test_db.add_transcription(
        100, 'Talk: <Q4> / Plan? | "v2" ' + ("a" * 90), "youtube", 3600.0
    )
    await test_db.complete_transcription(tid_long, language="en", speakers_count=0)
    await test_db.save_raw_text(tid_long, "[00:00] " + ("Long English transcript. " * 200))
    await test_db.save_formatted_text(tid_long, "• Summary bullet one\n• Summary bullet two")

    tr_spy = AsyncMock(
        return_value=FormattedResult(
            formatted_text="• Перевод первого пункта\n• Перевод второго пункта",
            model_used="openai/gpt-4o-mini",
        )
    )
    monkeypatch.setattr(media, "translate_youtube_text", tr_spy)
    bot1 = _make_bot()
    await media.handle_translate_callback(
        _make_callback(f"translate_{tid_long}", user_id=100, bot=bot1), config=cfg
    )
    assert tr_spy.await_args.args[0] == "• Summary bullet one\n• Summary bullet two"
    assert "Перевод первого пункта" in bot1.sent_messages[-1].text

    # 2. Long YouTube row with formatted_text=NULL and live raw_text -> explicit summary unavailable notice
    tid_no_sum = await test_db.add_transcription(100, "Failed Summary Video", "youtube", 3600.0)
    await test_db.complete_transcription(tid_no_sum, language="en", speakers_count=0)
    await test_db.save_raw_text(tid_no_sum, "[00:00] " + ("Long raw subtitles. " * 250))

    bot2 = _make_bot()
    await media.handle_translate_callback(
        _make_callback(f"translate_{tid_no_sum}", user_id=100, bot=bot2), config=cfg
    )
    assert "Саммари для этой записи недоступно" in bot2.sent_messages[-1].text
    assert "180 дней" not in bot2.sent_messages[-1].text

    # 3. Short YouTube row -> translates raw_text via translate_youtube_text
    tid_short = await test_db.add_transcription(100, "Short Video", "youtube", 40.0)
    await test_db.complete_transcription(tid_short, language="en", speakers_count=0)
    await test_db.save_raw_text(tid_short, "[00:00] Short English speech.")

    tr_spy.reset_mock()
    bot3 = _make_bot()
    await media.handle_translate_callback(
        _make_callback(f"translate_{tid_short}", user_id=100, bot=bot3), config=cfg
    )
    assert tr_spy.await_args.args[0] == "[00:00] Short English speech."

    # 3b. YouTube translation failure edits status message with error and does NOT resend raw subtitles
    monkeypatch.setattr(
        media,
        "translate_youtube_text",
        AsyncMock(return_value=FormattedResult(formatted_text="", model_used="none", error="Timeout")),
    )
    bot_tr_err = _make_bot()
    await media.handle_translate_callback(
        _make_callback(f"translate_{tid_long}", user_id=100, bot=bot_tr_err), config=cfg
    )
    assert len(bot_tr_err.sent_messages) == 1
    assert "Ошибка перевода" in bot_tr_err.sent_messages[0].edit_text.await_args.args[0]

    # 4. action_items on YouTube row passes raw_text & speakers_count=0, ignores detected_speakers, sanitizes & removes .txt
    ai_spy = AsyncMock(
        return_value=ActionItemsResult(
            key_moments=["Key moment " + ("details " * 550)],
            decisions=["Launch Friday"],
            action_items=[{"task": "Prepare release", "assignee": "Alex", "deadline": "Fri"}],
            detected_speakers={"1": "Alex"},
            model_used="openai/gpt-4o-mini",
        )
    )
    monkeypatch.setattr(media, "extract_meeting_action_items", ai_spy)
    bot4 = _make_bot()
    await media.handle_action_items_callback(
        _make_callback(f"action_items:{tid_long}", user_id=100, bot=bot4), None, config=cfg
    )
    row_long_after = await test_db.get_transcription(tid_long)
    assert ai_spy.await_args.args[0] == row_long_after["raw_text"]
    assert ai_spy.await_args.kwargs["speakers_count"] == 0
    assert not row_long_after.get("speaker_names")
    assert len(bot4.sent_docs) == 1
    ai_doc_name = bot4.sent_docs[0]["filename"]
    assert ai_doc_name.endswith("_итоги.txt")
    assert len(ai_doc_name.removesuffix("_итоги.txt")) <= 80
    for bad_ch in '/\\:*?"<>|':
        assert bad_ch not in ai_doc_name
    assert not Path(bot4.sent_docs[0]["path"]).exists()


# ─── Dispatcher routing (youtube before media FSM), /start & /stats ─


async def test_dispatcher_youtube_interrupts_speaker_naming_fsm_and_start_stats_updated(
    test_db, monkeypatch
):
    cfg = _make_config(admin_id=999)
    storage = MemoryStorage()
    dp = Dispatcher(storage=storage)
    dp.workflow_data["config"] = cfg
    routers = (start.router, admin.router, yt_handler.router, media.router)
    for r in routers:
        r._parent_router = None
        dp.include_router(r)

    bot = Bot(token="123456:TESTTOKEN")
    sent_texts = []

    async def fake_make_request(bot_inst, method, timeout=None):
        text = getattr(method, "text", None)
        if text is not None:
            sent_texts.append(text)
        return TgMessage(
            message_id=len(sent_texts) + 1,
            date=datetime.datetime(2026, 12, 11, tzinfo=datetime.timezone.utc),
            chat=Chat(id=100, type="private"),
            text=text or "",
        )

    monkeypatch.setattr(bot.session, "make_request", fake_make_request)

    try:
        # 1. Seed active speaker-naming FSM for user 100
        tid = await test_db.add_transcription(100, "call.ogg", "voice", 30.0)
        await test_db.complete_transcription(tid, language="ru", speakers_count=2)
        await test_db.save_raw_text(tid, "🔵 Спикер 1 [00:00]\nПривет\n\n🟢 Спикер 2 [00:02]\nПока")
        fsm = FSMContext(storage=storage, key=StorageKey(bot_id=bot.id, chat_id=100, user_id=100))
        await fsm.set_state(media.SpeakerNamingStates.waiting_for_name)
        await fsm.set_data(
            {
                "transcription_id": tid,
                "current_step": 1,
                "speakers_count": 2,
                "draft_names": {},
                "initial_names": {},
                "draft_sources": {},
                "initial_sources": {},
                "touched_speakers": [],
                "snippets": {},
            }
        )

        # Short YouTube URL (28 chars, would pass validate_speaker_name!) interrupts FSM -> youtube.router
        monkeypatch.setattr(
            yt_handler,
            "fetch_youtube_subtitles",
            AsyncMock(side_effect=yt_service.YouTubeNoSubtitlesError("none")),
        )
        await dp.feed_update(
            bot,
            Update(
                update_id=1,
                message=TgMessage(
                    message_id=10,
                    date=datetime.datetime(2026, 12, 11, tzinfo=datetime.timezone.utc),
                    chat=Chat(id=100, type="private"),
                    from_user=User(id=100, is_bot=False, first_name="Owner"),
                    text="https://youtu.be/dQw4w9WgXcQ",
                ),
            ),
        )
        assert await fsm.get_state() is None
        assert any("нет доступных субтитров" in t for t in sent_texts)

        # 2. Normal speaker name still falls through youtube.router to media.router FSM
        await fsm.set_state(media.SpeakerNamingStates.waiting_for_name)
        await fsm.set_data(
            {
                "transcription_id": tid,
                "current_step": 1,
                "speakers_count": 2,
                "draft_names": {},
                "initial_names": {},
                "draft_sources": {},
                "initial_sources": {},
                "touched_speakers": [],
                "snippets": {},
            }
        )
        await dp.feed_update(
            bot,
            Update(
                update_id=2,
                message=TgMessage(
                    message_id=11,
                    date=datetime.datetime(2026, 12, 11, tzinfo=datetime.timezone.utc),
                    chat=Chat(id=100, type="private"),
                    from_user=User(id=100, is_bot=False, first_name="Owner"),
                    text="Иван",
                ),
            ),
        )
        assert (await fsm.get_data())["draft_names"] == {"1": "Иван"}
        assert (await fsm.get_data())["current_step"] == 2

        # 3. /start mentions YouTube for both approved user and admin
        sent_texts.clear()
        await dp.feed_update(
            bot,
            Update(
                update_id=3,
                message=TgMessage(
                    message_id=12,
                    date=datetime.datetime(2026, 12, 11, tzinfo=datetime.timezone.utc),
                    chat=Chat(id=100, type="private"),
                    from_user=User(id=100, is_bot=False, first_name="Owner"),
                    text="/start",
                ),
            ),
        )
        assert any("YouTube" in t for t in sent_texts)

        sent_texts.clear()
        await dp.feed_update(
            bot,
            Update(
                update_id=4,
                message=TgMessage(
                    message_id=13,
                    date=datetime.datetime(2026, 12, 11, tzinfo=datetime.timezone.utc),
                    chat=Chat(id=999, type="private"),
                    from_user=User(id=999, is_bot=False, first_name="Admin"),
                    text="/start",
                ),
            ),
        )
        assert any("YouTube" in t for t in sent_texts)

        # 4. /stats shows separate YouTube count line
        yt_id = await test_db.add_transcription(100, "Demo Video", "youtube", 1800.0)
        await test_db.complete_transcription(yt_id, language="ru", speakers_count=0)
        monkeypatch.setattr(
            "bot.services.formatter.get_openrouter_balance",
            AsyncMock(return_value={"remaining": 5.0}),
        )
        sent_texts.clear()
        await dp.feed_update(
            bot,
            Update(
                update_id=5,
                message=TgMessage(
                    message_id=14,
                    date=datetime.datetime(2026, 12, 11, tzinfo=datetime.timezone.utc),
                    chat=Chat(id=999, type="private"),
                    from_user=User(id=999, is_bot=False, first_name="Admin"),
                    text="/stats",
                ),
            ),
        )
        assert any("🎬 YouTube-роликов: 1" in t for t in sent_texts)
        assert any("📝 Расшифровок аудио: 1" in t for t in sent_texts)
    finally:
        for r in routers:
            r._parent_router = None
        await bot.session.close()
