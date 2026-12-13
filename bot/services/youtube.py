"""YouTube subtitle extraction service (metadata + single-track download, no media download)."""

from __future__ import annotations

import asyncio
import html
import io
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx

logger = logging.getLogger(__name__)

ALLOWED_YOUTUBE_HOSTS = frozenset(
    {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
)
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_URL_CANDIDATE_RE = re.compile(
    r"(?:https?://[^\s<>\"']+|(?<![A-Za-z0-9._@:/-])(?:www\.|m\.)?youtube\.com/[^\s<>\"']+|(?<![A-Za-z0-9._@:/-])youtu\.be/[^\s<>\"']+)",
    re.IGNORECASE,
)
_TRAILING_PUNCT = ".,;:!?)]}>\"'"

MAX_SUBTITLE_REDIRECTS = 3
MAX_SUBTITLE_BYTES = 5 * 1024 * 1024  # 5 MiB safety cap
SUBTITLE_HTTP_TIMEOUT = 30.0
YTDLP_EXTRACT_TIMEOUT = 30.0
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_VTT_TIME_RE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*"
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^<>]+>")
_INVALID_FILENAME_CHARS_RE = re.compile(r'[/\\:*?"<>|\x00-\x1f]')


class YouTubeError(RuntimeError):
    """Base error for YouTube subtitle extraction."""


class YouTubeLiveStreamError(YouTubeError):
    """Active live stream or upcoming premiere is not supported."""


class YouTubeDurationExceededError(YouTubeError):
    """Video exceeds maximum allowed duration."""

    def __init__(self, duration_seconds: float, max_duration_seconds: int):
        super().__init__(
            f"Video duration {duration_seconds:.0f}s exceeds limit {max_duration_seconds}s"
        )
        self.duration_seconds = duration_seconds
        self.max_duration_seconds = max_duration_seconds


class YouTubeNoSubtitlesError(YouTubeError):
    """No usable subtitle track or no spoken text in subtitles."""


class YouTubeVideoUnavailableError(YouTubeError):
    """Video is private, deleted, unavailable, or age-restricted."""


class YouTubeFetchError(YouTubeError):
    """Transient network, timeout, HTTP 429, soft-block, or SSRF/size error."""


class YouTubeAuthError(YouTubeFetchError):
    """YouTube rejected request with LOGIN_REQUIRED / bot verification (cookies expired or missing)."""


@dataclass
class YouTubeLinkParseResult:
    """Result of scanning a message for YouTube URLs."""

    has_youtube_link: bool
    video_id: str | None = None
    canonical_url: str | None = None


@dataclass
class SelectedSubtitleTrack:
    """Single subtitle track chosen from yt-dlp metadata."""

    language_code: str
    raw_lang_key: str
    is_auto: bool
    ext: str
    url: str
    http_headers: dict[str, str] = field(default_factory=dict)


@dataclass
class YouTubeSubtitleResult:
    """Extracted metadata and cleaned timestamped subtitle text."""

    video_id: str
    title: str
    duration_seconds: float
    language: str
    text: str
    is_auto: bool = False


def sanitize_filename(name: str | None, *, fallback: str = "document", max_len: int = 80) -> str:
    """Sanitize untrusted titles/filenames for Telegram .txt document exports."""
    if not name:
        return fallback
    cleaned = _INVALID_FILENAME_CHARS_RE.sub(" ", str(name))
    cleaned = " ".join(cleaned.split()).strip(" .")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" .")
    return cleaned or fallback


def parse_youtube_message(text: str | None) -> YouTubeLinkParseResult:
    """Extract the first valid YouTube video link from text, enforcing strict host allowlist."""
    if not text:
        return YouTubeLinkParseResult(has_youtube_link=False)

    saw_youtube_host = False
    for match in _URL_CANDIDATE_RE.finditer(text):
        raw_url = match.group(0).rstrip(_TRAILING_PUNCT)
        candidate = raw_url if re.match(r"^https?://", raw_url, re.IGNORECASE) else f"https://{raw_url}"
        try:
            parts = urlsplit(candidate)
        except ValueError:
            continue

        if parts.scheme.lower() not in ("http", "https"):
            continue
        if parts.username is not None or parts.password is not None:
            continue

        host = (parts.hostname or "").lower()
        if host not in ALLOWED_YOUTUBE_HOSTS:
            continue

        saw_youtube_host = True
        video_id = _extract_video_id_from_parts(host, parts.path, parts.query)
        if video_id:
            return YouTubeLinkParseResult(
                has_youtube_link=True,
                video_id=video_id,
                canonical_url=f"https://www.youtube.com/watch?v={video_id}",
            )

    return YouTubeLinkParseResult(has_youtube_link=saw_youtube_host)


def contains_youtube_link(text: str | None) -> bool:
    """Return True if text contains any URL belonging to the YouTube host allowlist."""
    return parse_youtube_message(text).has_youtube_link


def _extract_video_id_from_parts(host: str, path: str, query: str) -> str | None:
    segments = [seg for seg in path.split("/") if seg]
    if host == "youtu.be":
        if segments and VIDEO_ID_RE.fullmatch(segments[0]):
            return segments[0]
        return None

    if segments and segments[0] == "watch":
        v_values = parse_qs(query).get("v") or []
        if v_values and VIDEO_ID_RE.fullmatch(v_values[0]):
            return v_values[0]
        return None

    if len(segments) >= 2 and segments[0] in ("shorts", "live"):
        if VIDEO_ID_RE.fullmatch(segments[1]):
            return segments[1]
        return None

    return None


def normalize_language_code(code: str | None) -> str:
    """Normalize BCP-47 / yt-dlp language tags (e.g. ru-RU, en-orig) to base ISO 639-1."""
    if not code or not isinstance(code, str):
        return ""
    cleaned = code.strip().lower()
    if cleaned.endswith("-orig"):
        cleaned = cleaned[:-5]
    base = re.split(r"[-_]", cleaned, maxsplit=1)[0]
    return base if base.isalpha() else ""


def _pick_track_format(entries: object) -> tuple[str, str, dict[str, str]] | None:
    """Pick preferred json3 or fallback vtt format entry from yt-dlp subtitle list."""
    if not isinstance(entries, list):
        return None

    best_vtt: tuple[str, str, dict[str, str]] | None = None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        ext = str(entry.get("ext") or "").lower()
        protocol = str(entry.get("protocol") or "").lower()
        if protocol in ("m3u8", "m3u8_native"):
            continue
        url = entry.get("url")
        if not isinstance(url, str) or not url.strip():
            continue
        clean_url = url.strip()
        try:
            if (urlsplit(clean_url).hostname or "").lower() == "manifest.googlevideo.com":
                continue
        except ValueError:
            continue
        headers = entry.get("http_headers")
        safe_headers = (
            {str(k): str(v) for k, v in headers.items() if isinstance(k, str) and isinstance(v, str)}
            if isinstance(headers, dict)
            else {}
        )
        if ext == "json3":
            return ("json3", clean_url, safe_headers)
        if ext == "vtt" and best_vtt is None:
            best_vtt = ("vtt", clean_url, safe_headers)
    return best_vtt


def _filter_caption_dict(raw_map: object) -> dict[str, tuple[str, str, dict[str, str]]]:
    """Filter yt-dlp subtitles/automatic_captions, removing live_chat and unsupported formats."""
    if not isinstance(raw_map, dict):
        return {}
    result: dict[str, tuple[str, str, dict[str, str]]] = {}
    for key, entries in raw_map.items():
        if not isinstance(key, str) or key.strip().lower() == "live_chat":
            continue
        picked = _pick_track_format(entries)
        if picked is not None:
            result[key] = picked
    return result


def select_subtitle_track(info: dict) -> SelectedSubtitleTrack | None:
    """Deterministically pick a single subtitle track avoiding live_chat and random auto-translations."""
    manual_tracks = _filter_caption_dict(info.get("subtitles"))
    auto_tracks = _filter_caption_dict(info.get("automatic_captions"))

    if not manual_tracks and not auto_tracks:
        return None

    orig_lang = normalize_language_code(info.get("language"))
    if not orig_lang:
        for key in auto_tracks:
            if key.lower().endswith("-orig"):
                orig_lang = normalize_language_code(key)
                if orig_lang:
                    break

    def _find_manual(target_base: str) -> SelectedSubtitleTrack | None:
        # Prefer exact match first, then regional subtag (e.g. ru before ru-RU)
        exact_matches = [k for k in manual_tracks if k.lower() == target_base]
        subtag_matches = [
            k for k in manual_tracks if k not in exact_matches and normalize_language_code(k) == target_base
        ]
        for key in exact_matches + subtag_matches:
            ext, url, headers = manual_tracks[key]
            return SelectedSubtitleTrack(
                language_code=target_base,
                raw_lang_key=key,
                is_auto=False,
                ext=ext,
                url=url,
                http_headers=headers,
            )
        return None

    def _find_auto(target_base: str) -> SelectedSubtitleTrack | None:
        orig_matches = [
            k for k in auto_tracks if k.lower().endswith("-orig") and normalize_language_code(k) == target_base
        ]
        exact_matches = [k for k in auto_tracks if k.lower() == target_base]
        subtag_matches = [
            k
            for k in auto_tracks
            if k not in orig_matches
            and k not in exact_matches
            and normalize_language_code(k) == target_base
        ]
        for key in orig_matches + exact_matches + subtag_matches:
            ext, url, headers = auto_tracks[key]
            return SelectedSubtitleTrack(
                language_code=target_base,
                raw_lang_key=key,
                is_auto=True,
                ext=ext,
                url=url,
                http_headers=headers,
            )
        return None

    # 1. Original video language: manual -> auto (preferring *-orig)
    if orig_lang:
        found = _find_manual(orig_lang) or _find_auto(orig_lang)
        if found:
            return found

    # 2. Fallback: manual (ru -> en -> first available manual)
    for lang in ("ru", "en"):
        found = _find_manual(lang)
        if found:
            return found
    if manual_tracks:
        first_key = next(iter(manual_tracks))
        ext, url, headers = manual_tracks[first_key]
        return SelectedSubtitleTrack(
            language_code=normalize_language_code(first_key) or first_key.lower(),
            raw_lang_key=first_key,
            is_auto=False,
            ext=ext,
            url=url,
            http_headers=headers,
        )

    # 3. Fallback: *-orig in automatic_captions -> ru -> en (never arbitrary alphabetical auto-translation)
    for key, (ext, url, headers) in auto_tracks.items():
        if key.lower().endswith("-orig"):
            return SelectedSubtitleTrack(
                language_code=normalize_language_code(key) or "en",
                raw_lang_key=key,
                is_auto=True,
                ext=ext,
                url=url,
                http_headers=headers,
            )
    for lang in ("ru", "en"):
        found = _find_auto(lang)
        if found:
            return found

    return None


def is_allowed_subtitle_url(url: str) -> bool:
    """Validate that a subtitle download or redirect URL stays strictly on HTTPS YouTube/Google hosts."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False

    if parts.scheme.lower() != "https":
        return False
    if parts.username is not None or parts.password is not None:
        return False

    host = (parts.hostname or "").lower()
    if not host:
        return False
    return (
        host == "youtube.com"
        or host.endswith(".youtube.com")
        or host.endswith(".googlevideo.com")
        or host.endswith(".google.com")
    )


def _sync_download_subtitle_track(
    url: str,
    http_headers: dict[str, str] | None = None,
) -> str:
    """Download a single subtitle track via httpx with per-hop SSRF checks, 5 MiB cap, and soft-block detection."""
    current_url = url
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    if http_headers:
        for k, v in http_headers.items():
            # Never forward arbitrary Host headers
            if k.lower() != "host":
                headers[k] = v

    timeout = httpx.Timeout(timeout=SUBTITLE_HTTP_TIMEOUT, connect=15.0, read=SUBTITLE_HTTP_TIMEOUT)

    try:
        with httpx.Client(timeout=timeout, http2=True, follow_redirects=False) as client:
            for hop in range(MAX_SUBTITLE_REDIRECTS + 1):
                if not is_allowed_subtitle_url(current_url):
                    logger.warning("Blocked disallowed subtitle URL host: %s", current_url[:120])
                    raise YouTubeFetchError("Blocked disallowed subtitle URL")

                with client.stream("GET", current_url, headers=headers) as resp:
                    status = resp.status_code
                    content_type = (resp.headers.get("content-type") or "").lower()

                    if status in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location or hop >= MAX_SUBTITLE_REDIRECTS:
                            logger.warning(
                                "Subtitle redirect failed: status=%d hop=%d location=%s",
                                status,
                                hop,
                                bool(location),
                            )
                            raise YouTubeFetchError("Too many or invalid redirects")
                        current_url = urljoin(current_url, location)
                        continue

                    if status != 200:
                        logger.warning(
                            "YouTube subtitle download failed: status=%d content_type=%s",
                            status,
                            content_type,
                        )
                        raise YouTubeFetchError(f"HTTP {status}")

                    chunks: list[bytes] = []
                    total_bytes = 0
                    for chunk in resp.iter_bytes():
                        total_bytes += len(chunk)
                        if total_bytes > MAX_SUBTITLE_BYTES:
                            logger.warning(
                                "Subtitle response exceeded %d bytes cap", MAX_SUBTITLE_BYTES
                            )
                            raise YouTubeFetchError("Subtitle payload too large")
                        chunks.append(chunk)

                    raw_bytes = b"".join(chunks)
                    if not raw_bytes or not raw_bytes.strip():
                        logger.warning(
                            "YouTube soft-block detected: status=%d content_type=%s body_len=%d",
                            status,
                            content_type,
                            len(raw_bytes),
                        )
                        raise YouTubeFetchError("Empty HTTP 200 subtitle response")

                    text = raw_bytes.decode("utf-8", errors="replace")
                    stripped_lower = text.lstrip()[:32].lower()
                    if (
                        content_type.startswith("text/html")
                        or stripped_lower.startswith("<!doctype")
                        or stripped_lower.startswith("<html")
                    ):
                        logger.warning(
                            "YouTube HTML soft-block detected: status=%d content_type=%s body_len=%d",
                            status,
                            content_type,
                            len(raw_bytes),
                        )
                        raise YouTubeFetchError("HTML response instead of subtitles")

                    return text
    except httpx.HTTPError as e:
        logger.warning("YouTube subtitle HTTP transport error: %s", e)
        raise YouTubeFetchError(f"HTTP transport error: {e}") from e

    raise YouTubeFetchError("Redirect limit exceeded")


def parse_json3_subtitles(raw_text: str) -> list[tuple[float, str]]:
    """Parse YouTube json3 caption payload into (start_seconds, text) cues."""
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise YouTubeFetchError(f"Malformed json3 subtitles: {e}") from e

    if not isinstance(data, dict):
        raise YouTubeFetchError("Invalid json3 root object")

    cues: list[tuple[float, str]] = []
    for event in data.get("events") or []:
        if not isinstance(event, dict):
            continue
        segs = event.get("segs")
        if not isinstance(segs, list):
            continue
        start_ms = event.get("tStartMs", 0)
        try:
            start_sec = max(0.0, float(start_ms) / 1000.0)
        except (TypeError, ValueError):
            start_sec = 0.0
        parts = [seg.get("utf8", "") for seg in segs if isinstance(seg, dict) and isinstance(seg.get("utf8"), str)]
        combined = html.unescape(_TAG_RE.sub("", "".join(parts)))
        combined = " ".join(combined.split()).strip()
        if combined:
            cues.append((start_sec, combined))
    return cues


def parse_vtt_subtitles(raw_text: str) -> list[tuple[float, str]]:
    """Parse WebVTT caption payload into (start_seconds, text) cues."""
    cues: list[tuple[float, str]] = []
    lines = raw_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _VTT_TIME_RE.match(line)
        if not m:
            i += 1
            continue

        hours = int(m.group(1) or 0)
        minutes = int(m.group(2))
        seconds = int(m.group(3))
        millis = int(m.group(4))
        start_sec = hours * 3600 + minutes * 60 + seconds + millis / 1000.0

        i += 1
        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip():
            cleaned = html.unescape(_TAG_RE.sub("", lines[i]))
            cleaned = " ".join(cleaned.split()).strip()
            if cleaned:
                cue_lines.append(cleaned)
            i += 1

        combined = " ".join(cue_lines).strip()
        if combined:
            cues.append((start_sec, combined))
    return cues


def _format_cue_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _strip_prefix_on_boundary(text: str, prefix: str) -> str | None:
    """Strip prefix from text only when separated by a non-alphanumeric word boundary."""
    if not prefix or not text.startswith(prefix) or len(text) <= len(prefix):
        return None
    if prefix[-1].isalnum() and text[len(prefix)].isalnum():
        return None
    return text[len(prefix) :].strip()


def format_subtitle_paragraphs(
    cues: list[tuple[float, str]],
    *,
    interval_seconds: float = 60.0,
) -> tuple[str, float]:
    """Deduplicate rolling subtitle cues and group into timestamped paragraphs."""
    if not cues:
        return "", 0.0

    deduped: list[tuple[float, str]] = []
    prev_text = ""
    last_emitted = ""
    max_ts = 0.0

    for start_sec, text in cues:
        if start_sec > max_ts:
            max_ts = start_sec
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            continue
        if cleaned == prev_text or cleaned == last_emitted:
            prev_text = cleaned
            continue
        # Rolling ASR captions often repeat the previous cue (or its emitted second line) as a prefix
        remainder = _strip_prefix_on_boundary(cleaned, prev_text)
        if remainder is None and last_emitted and last_emitted != prev_text:
            remainder = _strip_prefix_on_boundary(cleaned, last_emitted)
        if remainder is not None:
            prev_text = cleaned
            if not remainder:
                continue
            last_emitted = remainder
            deduped.append((start_sec, remainder))
            continue
        prev_text = cleaned
        last_emitted = cleaned
        deduped.append((start_sec, cleaned))

    if not deduped:
        return "", max_ts

    paragraphs: list[str] = []
    current_start = deduped[0][0]
    current_parts: list[str] = []

    for start_sec, text in deduped:
        if current_parts and (start_sec - current_start) >= interval_seconds:
            paragraphs.append(f"[{_format_cue_timestamp(current_start)}] {' '.join(current_parts)}")
            current_start = start_sec
            current_parts = [text]
        else:
            current_parts.append(text)

    if current_parts:
        paragraphs.append(f"[{_format_cue_timestamp(current_start)}] {' '.join(current_parts)}")

    return "\n\n".join(paragraphs), max_ts


class _YtDlpWarningCollector:
    """Capture yt-dlp warnings/errors without polluting stdout."""

    def __init__(self) -> None:
        self.messages: list[str] = []

    def debug(self, msg: str) -> None:
        return

    def warning(self, msg: str) -> None:
        self.messages.append(str(msg))

    def error(self, msg: str) -> None:
        self.messages.append(str(msg))


def _sync_extract_youtube_info(
    canonical_url: str,
    *,
    cookies_file: str | None = None,
) -> dict:
    """Extract video metadata and subtitle track list via yt-dlp without downloading media."""
    import yt_dlp

    collector = _YtDlpWarningCollector()
    ydl_opts: dict = {
        "skip_download": True,
        "ignore_no_formats_error": True,
        "check_formats": False,
        "noplaylist": True,
        "cachedir": False,
        "quiet": True,
        "logger": collector,
        "socket_timeout": 15,
    }
    if cookies_file:
        try:
            cookie_text = Path(cookies_file).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as e:
            logger.warning("Could not read YouTube cookies file %s: %s", cookies_file, e)
        else:
            if cookie_text.strip():
                # Pass an in-memory StringIO buffer so yt-dlp never writes back to read-only mounts
                ydl_opts["cookiefile"] = io.StringIO(cookie_text)

    auth_markers = (
        "sign in to confirm you're",
        "sign in to confirm you\u2019re",
        "not a bot",
        "login_required",
        "cookies are no longer valid",
    )
    unavailable_markers = (
        "private video",
        "video unavailable",
        "has been removed",
        "sign in to confirm your age",
        "age-restricted",
        "members-only",
        "account associated with this video has been terminated",
        "this video is not available",
    )

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(canonical_url, download=False)
    except yt_dlp.utils.DownloadError as e:
        msg_lower = str(e).lower()
        if any(
            marker in msg_lower
            for marker in ("this live event will begin", "premieres in", "is live")
        ):
            raise YouTubeLiveStreamError(str(e)) from e
        if any(marker in msg_lower for marker in unavailable_markers):
            raise YouTubeVideoUnavailableError(str(e)) from e
        if any(marker in msg_lower for marker in auth_markers):
            raise YouTubeAuthError(str(e)) from e
        raise YouTubeFetchError(str(e)) from e

    if not isinstance(info, dict):
        raise YouTubeFetchError("yt-dlp returned empty metadata")

    # ignore_no_formats_error can downgrade LOGIN_REQUIRED / bot checks into warnings + empty captions
    if not (info.get("subtitles") or {}) and not (info.get("automatic_captions") or {}):
        joined_warnings = " ".join(collector.messages).lower()
        if any(marker in joined_warnings for marker in unavailable_markers):
            raise YouTubeVideoUnavailableError("Video unavailable or restricted")
        if any(marker in joined_warnings for marker in auth_markers):
            logger.warning(
                "YouTube metadata fetch blocked by bot/login check for %s", canonical_url
            )
            raise YouTubeAuthError("YouTube requires authentication / bot verification")

    return info


def _parse_and_format_subtitles(raw_payload: str, ext: str) -> tuple[str, float]:
    cues = (
        parse_json3_subtitles(raw_payload)
        if ext == "json3"
        else parse_vtt_subtitles(raw_payload)
    )
    return format_subtitle_paragraphs(cues)


async def fetch_youtube_subtitles(
    video_id: str,
    *,
    max_duration_seconds: int = 7200,
    cookies_file: str | None = None,
) -> YouTubeSubtitleResult:
    """Fetch metadata and one cleaned subtitle track for a validated YouTube video ID."""
    if not VIDEO_ID_RE.fullmatch(video_id):
        raise YouTubeVideoUnavailableError("Invalid YouTube video ID")

    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    try:
        extract_coro = (
            asyncio.to_thread(_sync_extract_youtube_info, canonical_url, cookies_file=cookies_file)
            if cookies_file
            else asyncio.to_thread(_sync_extract_youtube_info, canonical_url)
        )
        info = await asyncio.wait_for(
            extract_coro,
            timeout=YTDLP_EXTRACT_TIMEOUT,
        )
    except asyncio.TimeoutError as e:
        raise YouTubeFetchError("Timed out fetching YouTube metadata") from e

    live_status = str(info.get("live_status") or "").lower()
    if info.get("is_live") or live_status in ("is_live", "is_upcoming"):
        raise YouTubeLiveStreamError("Active or upcoming live streams are not supported")

    raw_duration = info.get("duration")
    duration: float | None = None
    if raw_duration is not None:
        try:
            parsed_dur = float(raw_duration)
            if parsed_dur > 0:
                duration = parsed_dur
        except (TypeError, ValueError):
            duration = None

    if duration is not None and duration > max_duration_seconds:
        raise YouTubeDurationExceededError(duration, max_duration_seconds)

    track = select_subtitle_track(info)
    if track is None:
        raise YouTubeNoSubtitlesError("No subtitle tracks available")

    try:
        raw_payload = await asyncio.wait_for(
            asyncio.to_thread(_sync_download_subtitle_track, track.url, track.http_headers),
            timeout=SUBTITLE_HTTP_TIMEOUT + 5.0,
        )
    except asyncio.TimeoutError as e:
        raise YouTubeFetchError("Timed out downloading YouTube subtitles") from e

    cleaned_text, max_ts = await asyncio.to_thread(
        _parse_and_format_subtitles, raw_payload, track.ext
    )

    if duration is None and max_ts > max_duration_seconds:
        raise YouTubeDurationExceededError(max_ts, max_duration_seconds)

    if not cleaned_text.strip():
        raise YouTubeNoSubtitlesError("Subtitle track contains no text")

    title = str(info.get("title") or "").strip() or video_id
    effective_duration = duration if duration is not None else max_ts

    return YouTubeSubtitleResult(
        video_id=video_id,
        title=title,
        duration_seconds=effective_duration,
        language=track.language_code or "en",
        text=cleaned_text,
        is_auto=track.is_auto,
    )
