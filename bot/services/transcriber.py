"""Speech-to-text transcription service using AssemblyAI REST API.

Uses httpx for HTTP calls (supports explicit write timeouts needed for uploads).
Supports automatic language detection and speaker diarization.
"""

import asyncio
import html
import logging
import re
import time
from dataclasses import dataclass, field

import httpx

from bot.config import load_config

logger = logging.getLogger(__name__)

# Speaker color emojis for Telegram output
SPEAKER_COLORS = ["🔵", "🟢", "🔴", "🟡", "🟣", "🟤", "⚪", "🟠"]

ASSEMBLYAI_BASE = "https://api.assemblyai.com/v2"

# Localization strings for different UI languages
LOCALIZATIONS = {
    "ru": {
        "title": "📝 Расшифровка аудио",
        "file": "📁 Файл",
        "duration": "⏱ Длительность",
        "speakers": "🗣 Спикеров",
        "language": "🌐 Язык",
        "model": "🤖 Формат",
        "speaker_label": "Спикер",
        "summary_title": "📌 Краткое содержание",
    },
    "en": {
        "title": "📝 Transcription",
        "file": "📁 File",
        "duration": "⏱ Duration",
        "speakers": "🗣 Speakers",
        "language": "🌐 Language",
        "model": "🤖 Model",
        "speaker_label": "Speaker",
        "summary_title": "📌 Summary",
    },
    # Add more as needed, default is English
}


@dataclass
class Utterance:
    """A single speaker utterance."""
    speaker: str       # e.g. "A", "B"
    text: str
    start_ms: int
    end_ms: int


@dataclass
class TranscriptionResult:
    """Result of a transcription."""
    text: str
    utterances: list[Utterance] = field(default_factory=list)
    language: str = ""
    speakers_count: int = 0
    confidence: float = 0.0
    audio_duration: float = 0.0
    error: str = ""


def _format_timestamp(ms: int) -> str:
    """Format milliseconds as MM:SS."""
    total_sec = ms // 1000
    minutes = total_sec // 60
    seconds = total_sec % 60
    return f"{minutes:02d}:{seconds:02d}"


def _speaker_emoji(speaker: str, speaker_map: dict) -> str:
    """Get a color emoji for a speaker, assigning new colors as needed."""
    if speaker not in speaker_map:
        idx = len(speaker_map) % len(SPEAKER_COLORS)
        speaker_map[speaker] = SPEAKER_COLORS[idx]
    return speaker_map[speaker]


_UPLOAD_CHUNK_SIZE = 256 * 1024  # 256 KiB streaming chunks
_RETRIABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


async def _aiter_file_chunks(file_path: str, chunk_size: int | None = None):
    """Yield binary chunks asynchronously without buffering the entire WAV in RAM."""
    size = chunk_size if chunk_size is not None else _UPLOAD_CHUNK_SIZE
    with open(file_path, "rb") as f:
        while True:
            chunk = await asyncio.to_thread(f.read, size)
            if not chunk:
                break
            yield chunk


async def _async_upload_file(api_key: str, wav_path: str) -> str:
    """Upload audio file to AssemblyAI via async chunked streaming (cancel-safe).

    Retries transient network/429/5xx errors with bounded backoff.
    """
    import os

    file_size = os.path.getsize(wav_path)
    logger.info("Uploading %s (%d bytes) to AssemblyAI...", wav_path, file_size)

    headers = {
        "authorization": api_key,
        "content-type": "application/octet-stream",
        "content-length": str(file_size),
    }

    timeout = httpx.Timeout(timeout=300.0, connect=30.0, read=300.0, write=300.0)
    t0 = time.monotonic()
    max_retries = 3
    resp = None

    async with httpx.AsyncClient(timeout=timeout, http2=True) as client:
        for attempt in range(max_retries):
            try:
                resp = await client.post(
                    f"{ASSEMBLYAI_BASE}/upload",
                    headers=headers,
                    content=_aiter_file_chunks(wav_path),
                )
            except httpx.RequestError as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"Сетевая ошибка при загрузке аудио в AssemblyAI после {max_retries} попыток: {e}"
                    ) from e
                delay = 2 * (attempt + 1)
                logger.warning("Upload attempt %d failed: %s. Retrying in %ds...", attempt + 1, e, delay)
                await asyncio.sleep(delay)
                continue

            if resp.status_code == 200:
                break
            if resp.status_code in _RETRIABLE_HTTP_STATUSES and attempt < max_retries - 1:
                delay = 2 * (attempt + 1)
                logger.warning(
                    "Upload attempt %d returned HTTP %d. Retrying in %ds...",
                    attempt + 1,
                    resp.status_code,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            raise RuntimeError(f"AssemblyAI upload failed ({resp.status_code}): {resp.text[:200]}")

    elapsed = time.monotonic() - t0
    if resp is None or resp.status_code != 200:
        raise RuntimeError("AssemblyAI upload failed")

    try:
        data = resp.json()
        upload_url = data["upload_url"]
    except (ValueError, KeyError, TypeError) as e:
        raise RuntimeError(f"AssemblyAI upload returned invalid JSON: {e}") from e
    logger.info("File uploaded to AssemblyAI in %.1fs: %s", elapsed, upload_url)
    return upload_url


async def _async_create_transcript(api_key: str, audio_url: str) -> str:
    """Submit transcription request asynchronously with bounded retries. Returns transcript ID."""
    headers = {
        "authorization": api_key,
        "content-type": "application/json",
    }
    payload = {
        "audio_url": audio_url,
        "speech_models": ["universal-2"],
        "speaker_labels": True,
        "language_detection": True,
    }

    timeout = httpx.Timeout(timeout=30.0)
    max_retries = 3
    resp = None

    async with httpx.AsyncClient(timeout=timeout, http2=True) as client:
        for attempt in range(max_retries):
            try:
                resp = await client.post(
                    f"{ASSEMBLYAI_BASE}/transcript",
                    headers=headers,
                    json=payload,
                )
            except httpx.RequestError as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(f"AssemblyAI transcript request network error: {e}") from e
                delay = 2 * (attempt + 1)
                logger.warning(
                    "Create transcript attempt %d failed: %s. Retrying in %ds...",
                    attempt + 1,
                    e,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            if resp.status_code == 200:
                break
            if resp.status_code in _RETRIABLE_HTTP_STATUSES and attempt < max_retries - 1:
                delay = 2 * (attempt + 1)
                logger.warning(
                    "Create transcript attempt %d returned HTTP %d. Retrying in %ds...",
                    attempt + 1,
                    resp.status_code,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            raise RuntimeError(
                f"AssemblyAI transcript request failed ({resp.status_code}): {resp.text[:200]}"
            )

    if resp is None or resp.status_code != 200:
        raise RuntimeError("AssemblyAI transcript request failed")

    try:
        data = resp.json()
        transcript_id = data["id"]
    except (ValueError, KeyError, TypeError) as e:
        raise RuntimeError(f"AssemblyAI transcript response invalid JSON: {e}") from e
    logger.info("Transcript requested: %s", transcript_id)
    return transcript_id


async def _async_poll_transcript(
    api_key: str,
    transcript_id: str,
    max_wait_seconds: int = 1800,
    max_consecutive_errors: int = 5,
    poll_interval_seconds: float = 3.0,
) -> dict:
    """Cancel-safe async polling using one shared httpx.AsyncClient and await asyncio.sleep."""
    headers = {"authorization": api_key}
    url = f"{ASSEMBLYAI_BASE}/transcript/{transcript_id}"
    timeout = httpx.Timeout(timeout=30.0)
    start_time = time.monotonic()
    consecutive_errors = 0

    async with httpx.AsyncClient(timeout=timeout, http2=True) as client:
        while True:
            elapsed = time.monotonic() - start_time
            if elapsed > max_wait_seconds:
                raise RuntimeError(
                    f"Транскрипция {transcript_id} не завершилась за "
                    f"{max_wait_seconds // 60} минут. Попробуйте ещё раз."
                )

            try:
                resp = await client.get(url, headers=headers)
            except httpx.RequestError as e:
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"Сетевая ошибка при опросе транскрипции {transcript_id}: {e}"
                    ) from e
                delay = min(30, 2 ** consecutive_errors)
                logger.warning(
                    "Poll %s network error (%d/%d): %s. Retrying in %ds...",
                    transcript_id,
                    consecutive_errors,
                    max_consecutive_errors,
                    e,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            if resp.status_code != 200:
                if resp.status_code in _RETRIABLE_HTTP_STATUSES:
                    consecutive_errors += 1
                    if consecutive_errors >= max_consecutive_errors:
                        raise RuntimeError(
                            f"AssemblyAI poll failed ({resp.status_code}): {resp.text[:200]}"
                        )
                    delay = min(30, 2 ** consecutive_errors)
                    logger.warning(
                        "Poll %s returned HTTP %d (%d/%d). Retrying in %ds...",
                        transcript_id,
                        resp.status_code,
                        consecutive_errors,
                        max_consecutive_errors,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(
                    f"AssemblyAI poll failed ({resp.status_code}): {resp.text[:200]}"
                )

            try:
                data = resp.json()
                status = data["status"]
            except (ValueError, KeyError, TypeError) as e:
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"AssemblyAI poll returned malformed response for {transcript_id}: {e}"
                    ) from e
                delay = min(30, 2 ** consecutive_errors)
                logger.warning(
                    "Poll %s malformed JSON (%d/%d): %s. Retrying in %ds...",
                    transcript_id,
                    consecutive_errors,
                    max_consecutive_errors,
                    e,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            consecutive_errors = 0

            if status == "completed":
                logger.info("Transcript %s completed in %.1fs", transcript_id, elapsed)
                return data
            if status == "error":
                error = data.get("error") or "Unknown error"
                raise RuntimeError(f"Ошибка распознавания: {error}")

            logger.debug("Transcript %s status: %s (%.0fs elapsed)", transcript_id, status, elapsed)
            await asyncio.sleep(poll_interval_seconds)


async def transcribe_audio(wav_path: str) -> TranscriptionResult:
    """Transcribe an audio file using AssemblyAI REST API with cancel-safe httpx.AsyncClient."""
    config = load_config()
    api_key = config.assemblyai.api_key

    if not api_key:
        raise RuntimeError("ASSEMBLYAI_API_KEY не настроен")

    # Step 1: Upload (async chunked streaming)
    upload_url = await _async_upload_file(api_key, wav_path)

    # Step 2: Create transcript
    transcript_id = await _async_create_transcript(api_key, upload_url)

    # Step 3: Poll for result (cancel-safe async loop with shared httpx.AsyncClient)
    data = await _async_poll_transcript(api_key, transcript_id)

    # Step 4: Parse result (normalize nullable API fields for silent/non-speech audio)
    utterances = []
    for u in data.get("utterances") or []:
        if not isinstance(u, dict):
            continue
        utterances.append(Utterance(
            speaker=str(u.get("speaker") or "A"),
            text=str(u.get("text") or ""),
            start_ms=int(u.get("start") or 0),
            end_ms=int(u.get("end") or 0),
        ))

    speakers = {u.speaker for u in utterances}

    result = TranscriptionResult(
        text=data.get("text") or "",
        utterances=utterances,
        language=data.get("language_code") or "",
        speakers_count=len(speakers),
        confidence=float(data.get("confidence") or 0.0),
        audio_duration=float(data.get("audio_duration") or 0.0),
    )

    return result


def format_transcription(
    result: TranscriptionResult,
    file_name: str,
    duration_str: str,
    llm_text: str | None = None,
    llm_model: str | None = None,
) -> str:
    """Format transcription result for Telegram message.
    
    If llm_text is provided, uses LLM-formatted text instead of raw utterances.
    """
    lang_code = result.language or "en"
    # Fallback to English if not in LOCALIZATIONS
    loc = LOCALIZATIONS.get(lang_code, LOCALIZATIONS["en"]) if lang_code in LOCALIZATIONS else LOCALIZATIONS["en"]
    
    lang_name = _get_language_name(result.language)
    
    header_lines = [
        loc["title"],
        "━━━━━━━━━━━━━━━━━━",
        f"{loc['file']}: {file_name}",
        f"{loc['duration']}: {duration_str}",
        f"{loc['speakers']}: {result.speakers_count}",
        f"{loc['language']}: {lang_name}",
    ]
    if llm_model and llm_model != "none":
        model_short = llm_model.split("/")[-1].split(":")[0]
        header_lines.append(f"{loc['model']}: {model_short}")
    header_lines.append("━━━━━━━━━━━━━━━━━━\n")
    header = "\n".join(header_lines) + "\n"

    # Use LLM-formatted text if available
    if llm_text:
        body = llm_text + "\n"
    elif result.utterances:
        speaker_map = {}
        body_parts = []
        for u in result.utterances:
            emoji = _speaker_emoji(u.speaker, speaker_map)
            ts = _format_timestamp(u.start_ms)
            speaker_num = list(speaker_map.keys()).index(u.speaker) + 1
            body_parts.append(f"{emoji} {loc['speaker_label']} {speaker_num} [{ts}]\n{u.text}\n")
        body = "\n".join(body_parts)
    else:
        body = (result.text or "") + "\n"

    return header + body


def split_message(text: str, max_len: int = 4096) -> list[str]:
    """Split a long message into chunks that fit Telegram's limit.

    Prefers newline boundaries and avoids cutting inside an HTML entity
    (e.g. &lt;, &gt;, &amp;) when hard-splitting a long line.
    """
    if len(text) <= max_len:
        return [text]

    parts = []
    while text:
        if len(text) <= max_len:
            parts.append(text)
            break
        cut = text.rfind("\n", 0, max_len)
        if cut <= 0:
            cut = max_len
            # Step back if cut splits an HTML entity like &amp; or &lt;
            amp = text.rfind("&", max(0, cut - 12), cut)
            if amp > 0 and ";" not in text[amp:cut]:
                cut = amp
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")

    return parts


LANGUAGE_MAP = {
    "ru": "Русский",
    "en": "English",
    "uk": "Українська",
    "de": "Deutsch",
    "fr": "Français",
    "es": "Español",
    "it": "Italiano",
    "pt": "Português",
    "pl": "Polski",
    "ja": "日本語",
    "zh": "中文",
    "ko": "한국어",
    "tr": "Türkçe",
    "ar": "العربية",
    "hi": "हिन्दी",
}


def _get_language_name(code: str) -> str:
    """Convert language code to human-readable name."""
    if not code:
        return "Не определён"
    return LANGUAGE_MAP.get(code, code)


MAX_SPEAKER_NAME_LENGTH = 50
_SPEAKER_LABEL_RE = re.compile(r"(?<!\w)(?:Спикер|Speaker)[ \t]+(\d+)(?!\d)", re.IGNORECASE)
_SPEAKER_HEADER_LINE_RE = re.compile(
    r"^[^\n]*?(?:Спикер|Speaker)\s+(\d+)(?!\d)\s*\[\d{2,}:\d{2}\]\s*$",
    re.IGNORECASE,
)


def speaker_color_for_number(speaker_num: int) -> str:
    """Return the color emoji corresponding to a 1-based speaker number."""
    return SPEAKER_COLORS[(speaker_num - 1) % len(SPEAKER_COLORS)]


def validate_speaker_name(raw_input: str | None) -> tuple[str | None, str | None]:
    """Validate and normalize a user-supplied speaker name.

    Returns (cleaned_name, None) on success or (None, error_message) on failure.
    """
    if raw_input is None:
        return None, "❌ Введите текстовое имя спикера (до 50 символов, одной строкой)."

    if "\n" in raw_input or "\r" in raw_input:
        return None, "❌ Имя спикера должно быть в одну строку (без переносов)."

    cleaned = raw_input.strip()
    if not cleaned:
        return None, "❌ Имя спикера не может быть пустым. Введите имя или нажмите «Пропустить»."

    if cleaned.startswith("/"):
        return None, "❌ Команды не могут использоваться как имя спикера."

    if len(cleaned) > MAX_SPEAKER_NAME_LENGTH:
        return (
            None,
            f"❌ Имя слишком длинное ({len(cleaned)} симв.). Максимум — {MAX_SPEAKER_NAME_LENGTH} символов.",
        )

    return cleaned, None


_PLACEHOLDER_SPEAKER_NAMES = frozenset(
    {"неизвестно", "неизвестный", "unknown", "n/a", "none", "null", "speaker", "спикер"}
)
_HEADER_SEPARATOR = "━━━━━━━━━━━━━━━━━━"


def filter_ai_speaker_names(raw_names: object, speakers_count: int) -> dict[str, str]:
    """Validate and filter AI-detected speaker names against range and placeholder rules."""
    if not isinstance(raw_names, dict) or speakers_count < 2:
        return {}

    filtered: dict[str, str] = {}
    for raw_key, raw_val in raw_names.items():
        if not isinstance(raw_val, str):
            continue
        if isinstance(raw_key, bool):
            continue
        try:
            speaker_num = int(str(raw_key).strip())
        except (ValueError, TypeError):
            continue
        if speaker_num < 1 or speaker_num > speakers_count:
            continue

        cleaned, error = validate_speaker_name(raw_val)
        if error is not None or cleaned is None:
            continue
        if _SPEAKER_LABEL_RE.fullmatch(cleaned):
            continue
        if cleaned.casefold() in _PLACEHOLDER_SPEAKER_NAMES:
            continue

        filtered[str(speaker_num)] = cleaned
    return filtered


def extract_meaningful_text(source_text: str | None) -> str:
    """Return spoken transcript content without metadata headers or speaker-header lines."""
    if not source_text:
        return ""

    lines = source_text.splitlines()
    # If falling back to formatted_text, skip metadata header framed by two separator lines
    sep_indices = [i for i, line in enumerate(lines) if line.strip() == _HEADER_SEPARATOR]
    if len(sep_indices) >= 2 and sep_indices[0] <= 2:
        lines = lines[sep_indices[1] + 1 :]

    meaningful_lines = [
        line.strip()
        for line in lines
        if line.strip() and not _SPEAKER_HEADER_LINE_RE.match(line)
    ]
    return " ".join(meaningful_lines).strip()


def apply_speaker_names(
    text: str,
    speaker_names: dict[str, str] | None,
    *,
    escape_html: bool = False,
) -> str:
    """Deterministically replace 'Спикер N' / 'Speaker N' labels with assigned names.

    Uses a single-pass regex with a trailing non-digit boundary (?!\\d) so
    'Спикер 1' never corrupts 'Спикер 10' and sequential substitutions cannot
    collide. When escape_html=True, escapes the rendered result for Telegram
    ParseMode.HTML while leaving raw DB / .txt outputs unescaped.
    """
    if not text:
        return ""

    if speaker_names:
        normalized = {
            str(k): v
            for k, v in speaker_names.items()
            if isinstance(v, str) and v
        }
        if normalized:
            text = _SPEAKER_LABEL_RE.sub(
                lambda m: normalized.get(m.group(1), m.group(0)),
                text,
            )

    if escape_html:
        return html.escape(text, quote=False)
    return text


def extract_speaker_snippet(
    raw_text: str | None,
    speaker_num: int,
    max_len: int = 100,
) -> str | None:
    """Extract a short quote of the speaker's first utterance from raw_text."""
    if not raw_text:
        return None

    lines = raw_text.splitlines()
    collecting = False
    collected: list[str] = []

    for line in lines:
        header_match = _SPEAKER_HEADER_LINE_RE.match(line.strip())
        if header_match:
            if collecting:
                break
            if int(header_match.group(1)) == speaker_num:
                collecting = True
            continue

        if collecting:
            stripped = line.strip()
            if not stripped:
                if collected:
                    break
                continue
            collected.append(stripped)

    if not collected:
        return None

    snippet = " ".join(" ".join(collected).split())
    if not snippet:
        return None
    if len(snippet) > max_len:
        return snippet[: max_len - 1].rstrip() + "…"
    return snippet
