# Project Context

## Overview

**Name:** VoiceToText Bot (`Voice-To-Text`)

**Description:** Private Telegram bot that transcribes voice messages, video notes, and audio/video
call recordings into speaker-diarized, verbatim-formatted text with summaries and on-demand Russian
translation.

**Documentation authority:** This Project Knowledge skill is the authoritative documentation.
[CONCEPT.md](../../../../CONCEPT.md) is kept only as a historical initial draft.

## Target Audience & Use Cases

- **Primary users:** The project author and a small group of colleagues (private, admin-approved
  access).
- **Primary use cases:**
  - Reading incoming voice messages during meetings when listening is impossible.
  - Getting quick summaries of long voice messages and call recordings before deciding whether to
    read the full transcript.
  - Extracting structured key moments, decisions, and action items (with owners and deadlines) from
    call recordings on demand.
  - Translating non-Russian transcriptions into Russian on demand.

## Core Problem

Colleagues and contacts frequently send voice messages or call recordings when there is no time or
ability to listen. Raw transcripts are hard to scan without speaker labels, punctuation, and
summaries; the bot produces readable verbatim text plus a concise summary directly inside Telegram.

## Live Capabilities (Current MVP)

- **Media intake:** Telegram voice messages, video notes, audio, video, and supported documents.
- **Speech-to-text & diarization:** Cloud transcription with speaker separation and automatic
  language detection.
- **Speaker naming (auto & manual):** Best-effort pre-publish AI detection of speaker names from
  forms of address (for recordings with ≥2 speakers), paired with a step-by-step dialog to edit,
  confirm, or reset names (`ai` vs `manual` provenance) across transcript body, summary, `.txt`
  export, action items, and subsequent Russian translation.
- **Verbatim LLM formatting & summary:** Adds punctuation, paragraph breaks, and a concise summary
  without altering or dropping transcript words; supports per-user `paid` / `free` mode switching
  with automatic fallback to free models.
- **On-demand meeting outcomes & action items:** Inline button (`📋 Решения и задачи`) under every
  transcription to extract key moments, decisions, and action items in the recording's original
  language, backfill unnamed speakers, and warn when AI-detected names conflict with manually saved
  names.
- **On-demand translation:** Inline button to translate non-Russian transcriptions into Russian.
- **Long-output ergonomics:** Periodic heartbeat updates during processing, Telegram chunking, and
  `.txt` export for long transcripts.
- **Access & cost visibility:** Admin-approved onboarding flow, user management commands, and
  AssemblyAI / OpenRouter balance reporting.

## Priorities & Development Approach

- **Delivery model:** Phased, feature-by-feature development via `user-spec-planning` on top of the
  live MVP.
- **Immediate next feature priority:** YouTube link intake (extract subtitles for summary, or offer
  full audio transcription and formatting). A previous YouTube integration was removed in commit
  `4dea085` due to cookies-handling complexity; any new design must address that reliability risk.
- **Deferred work:** Tracked in [backlog.md](../../../../backlog.md) (additional video link sources,
  Telegram >20 MB limit bypass, and v2/v3 ideas from `CONCEPT.md`).

## Scope Boundaries

**In scope:**
- Private invite-gated Telegram bot backed by cloud STT and LLM APIs.
- Video link intake starting with YouTube, with future extensibility to Google Drive, Zoom, Rutube,
  and direct video links.
- Potential Telegram 20 MB file-size limit bypass (e.g., Local Telegram Bot API Server) for long
  call videos.

**Out of scope:**
- Public launch, multi-tenant self-signup, or user billing/monetization.
- Web or mobile UI outside Telegram.
- Self-hosted local STT inference (such as local Whisper).
