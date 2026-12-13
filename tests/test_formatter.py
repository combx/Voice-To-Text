"""Unit tests for OpenRouter LLM formatting, fallback chain, and balance fetch."""

from types import SimpleNamespace
import httpx
import pytest

import bot.services.formatter as formatter


@pytest.fixture(autouse=True)
def reset_formatter_env(monkeypatch):
    monkeypatch.setattr(formatter, "_cached_free_models", [])
    monkeypatch.setattr(formatter, "_cached_free_models_expires_at", None)
    monkeypatch.setenv("BOT_TOKEN", "test-token")
    monkeypatch.setenv("ADMIN_ID", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("OPENROUTER_MODELS", "free/model-a:free,free/model-b:free")


def _fake_response(status_code: int = 200, json_data: dict | None = None, text: str = ""):
    return SimpleNamespace(
        status_code=status_code,
        text=text,
        json=lambda: json_data if json_data is not None else {},
    )


async def test_format_with_llm_skips_when_api_key_missing(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    res = await formatter.format_with_llm("Some text longer than ten chars", language="en")
    assert res.model_used == "none"
    assert res.formatted_text == "Some text longer than ten chars"
    assert res.error == "API key not configured"


async def test_format_with_llm_skips_very_short_text():
    res = await formatter.format_with_llm("short", language="en")
    assert res.model_used == "none"
    assert res.error == ""


async def test_paid_mode_falls_back_to_free_model_and_rejects_truncated_output(monkeypatch):
    attempted_models = []
    sent_prompts = []

    def fake_post(self, url, headers=None, json=None):
        model = json["model"]
        attempted_models.append(model)
        sent_prompts.append(json["messages"][0]["content"])

        if model == formatter.FAST_PAID_MODELS[0]:
            return _fake_response(status_code=503, text="upstream unavailable")
        if model == formatter.FAST_PAID_MODELS[1]:
            # Truncated output must be rejected by verbatim guard
            return _fake_response(200, {"choices": [{"message": {"content": "too short"}}]})
        return _fake_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "📌 Краткое содержание:\nКороткое резюме.\n\n"
                                "Это достаточно длинный исходный текст расшифровки."
                            )
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    raw_text = "Это достаточно длинный исходный текст расшифровки"
    res = await formatter.format_with_llm(raw_text, language="ru", duration_seconds=60.0, mode="paid")

    assert res.error == ""
    assert res.model_used == "free/model-a:free"
    assert attempted_models == [
        formatter.FAST_PAID_MODELS[0],
        formatter.FAST_PAID_MODELS[1],
        "free/model-a:free",
    ]
    # Audio > 40s instructs placing summary at the top with localized Russian heading and XML nonce isolation
    assert "Place the summary FIRST" in sent_prompts[0]
    assert "📌 Краткое содержание:" in sent_prompts[0]
    assert "<transcript_" in sent_prompts[0]


async def test_free_mode_skips_paid_models_and_places_short_summary_at_bottom(monkeypatch):
    attempted_models = []
    captured_prompts = []

    def fake_post(self, url, headers=None, json=None):
        attempted_models.append(json["model"])
        captured_prompts.append(json["messages"][0]["content"])
        return _fake_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "Hello world, this is a short audio.\n\n📌 Summary:\nGreeting."
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    res = await formatter.format_with_llm(
        "Hello world this is a short audio",
        language="en",
        duration_seconds=20.0,
        mode="free",
    )

    assert res.error == ""
    assert attempted_models == ["free/model-a:free"]
    assert "place the summary AT THE END" in captured_prompts[0]
    assert "📌 Summary:" in captured_prompts[0]
    assert "<transcript_" in captured_prompts[0]


async def test_translation_mode_rejects_under_50_percent_and_falls_back(monkeypatch):
    attempted = []

    def fake_post(self, url, headers=None, json=None):
        attempted.append(json["model"])
        if len(attempted) == 1:
            return _fake_response(200, {"choices": [{"message": {"content": "коротко"}}]})
        return _fake_response(
            200,
            {"choices": [{"message": {"content": "Краткий перевод текста."}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    source = "A slightly longer English sentence here"
    res = await formatter.format_with_llm(source, language="en", target_language="ru", mode="free")

    assert res.error == ""
    assert attempted == ["free/model-a:free", "free/model-b:free"]
    assert res.model_used == "free/model-b:free"
    assert res.formatted_text == "Краткий перевод текста."


async def test_format_with_llm_returns_raw_text_when_all_models_fail(monkeypatch):
    def fake_post(self, url, headers=None, json=None):
        return _fake_response(status_code=500, text="provider error")

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    raw_text = "Original transcription text that must survive failure"
    res = await formatter.format_with_llm(raw_text, language="en", mode="free")

    assert res.model_used == "none"
    assert res.formatted_text == raw_text
    assert res.error != ""


async def test_format_with_llm_returns_raw_text_on_total_timeout(monkeypatch):
    import time

    def slow_post(self, url, headers=None, json=None):
        time.sleep(0.2)
        return _fake_response(200, {"choices": [{"message": {"content": "too late" * 20}}]})

    monkeypatch.setattr(httpx.Client, "post", slow_post)
    monkeypatch.setattr(formatter, "LLM_TOTAL_TIMEOUT", 0.05)

    raw_text = "Original text preserved on total LLM timeout"
    res = await formatter.format_with_llm(raw_text, language="en", mode="free")

    assert res.model_used == "none"
    assert res.formatted_text == raw_text
    assert "Timeout" in res.error


async def test_free_model_discovery_filters_sorts_deduplicates_and_caches(monkeypatch):
    monkeypatch.setattr(formatter, "_cached_free_models", None)
    get_calls = 0

    def fake_get(self, url, **kwargs):
        nonlocal get_calls
        get_calls += 1
        return _fake_response(
            200,
            {
                "data": [
                    {"id": "paid/expensive-model", "context_length": 200000},
                    {"id": "small/model:free", "context_length": 8192},
                    {"id": "free/model-a:free", "context_length": 32000},
                    {"id": "discovered/medium:free", "context_length": 32768},
                    {"id": "discovered/large:free", "context_length": 131072},
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "get", fake_get)

    models_first = await formatter._get_models(mode="free")
    models_second = await formatter._get_models(mode="free")

    assert get_calls == 1
    assert models_first == models_second
    assert models_first == [
        "free/model-a:free",
        "free/model-b:free",
        "discovered/large:free",
        "discovered/medium:free",
    ]


async def test_free_model_discovery_falls_back_to_configured_on_error(monkeypatch):
    monkeypatch.setattr(formatter, "_cached_free_models", None)

    def failing_get(self, url, **kwargs):
        raise httpx.ConnectError("unreachable")

    monkeypatch.setattr(httpx.Client, "get", failing_get)

    models = await formatter._get_models(mode="free")
    assert models == ["free/model-a:free", "free/model-b:free"]


async def test_get_openrouter_balance_computes_remaining_and_handles_failure(monkeypatch):
    async def fake_get_ok(self, url, headers=None):
        return _fake_response(200, {"data": {"total_credits": 10.0, "total_usage": 2.75}})

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get_ok)
    bal = await formatter.get_openrouter_balance("or-test-key")
    assert bal == {"total_credits": 10.0, "total_usage": 2.75, "remaining": 7.25, "available": True}
    assert formatter.format_openrouter_balance(bal) == "$7.25"

    async def fake_get_err(self, url, headers=None):
        raise httpx.ConnectError("network down")

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get_err)
    fallback = await formatter.get_openrouter_balance("or-test-key")
    assert fallback == {"total_credits": 0.0, "total_usage": 0.0, "remaining": 0.0, "available": False}
    assert formatter.format_openrouter_balance(fallback) == "недоступен"


async def test_format_with_llm_rejects_finish_reason_length_null_content_and_strips_think(monkeypatch):
    attempted = []
    source = "Hello team, let us review the quarterly roadmap and finalize deployment steps today."

    def fake_post(self, url, headers=None, json=None):
        model = json["model"]
        attempted.append(model)
        if model == "m1:free":
            return _fake_response(
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"content": source + " Extra summary words."},
                        }
                    ]
                },
            )
        if model == "m2:free":
            return _fake_response(200, {"choices": [{"finish_reason": "stop", "message": {"content": None}}]})
        return _fake_response(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": f"<think>Planning punctuation carefully.</think>\n📌 Summary:\nRoadmap review.\n\n{source}"
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    res = await formatter.format_with_llm(
        source,
        language="en",
        duration_seconds=60.0,
        models=["m1:free", "m2:free", "m3:free"],
    )
    assert res.error == ""
    assert res.model_used == "m3:free"
    assert attempted == ["m1:free", "m2:free", "m3:free"]
    assert "<think>" not in res.formatted_text
    assert res.formatted_text.startswith("📌 Summary:")


async def test_verbatim_word_retention_allows_whitespace_reflow_and_rejects_truncation(monkeypatch):
    # Source has lots of extra blank lines; reflowing paragraphs reduces char length to ~89%
    # while preserving 100% of words -> must PASS (whereas old 95% char floor false-rejected it).
    words_line = "First second third fourth fifth"
    spaced_source = "\n\n\n\n".join([words_line] * 8)
    compact_output = " ".join([words_line] * 8)
    assert len(compact_output) < len(spaced_source) * 0.95
    assert len(compact_output) >= len(spaced_source) * 0.85

    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, headers=None, json=None: _fake_response(
            200, {"choices": [{"finish_reason": "stop", "message": {"content": compact_output}}]}
        ),
    )
    ok_res = await formatter.format_with_llm(spaced_source, language="en", models=["m1:free"])
    assert ok_res.error == ""
    assert ok_res.model_used == "m1:free"

    # Dropping >10% of words must fail on word_ratio < 0.90 EVEN WHEN char length >= 85% of source!
    dropped_words = " ".join([words_line] * 6)  # 30/40 words = 0.75 < 0.90
    padded_truncated = dropped_words + (" " * 50) + ("." * 40)
    assert len(padded_truncated) >= len(spaced_source) * 0.85
    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda self, url, headers=None, json=None: _fake_response(
            200, {"choices": [{"finish_reason": "stop", "message": {"content": padded_truncated}}]}
        ),
    )
    bad_res = await formatter.format_with_llm(spaced_source, language="en", models=["m1:free"])
    assert bad_res.model_used == "none"
    assert bad_res.formatted_text == spaced_source
    assert "word retention" in bad_res.error


async def test_unclosed_and_think_only_responses_trigger_fallback_and_linear_time(monkeypatch):
    attempted = []
    source = "Hello team, let us review the quarterly roadmap and finalize deployment steps today."

    def fake_post(self, url, headers=None, json=None):
        model = json["model"]
        attempted.append(model)
        if model == "m1:free":
            # Unclosed leading <think> must be discarded -> empty -> fallback
            return _fake_response(
                200,
                {"choices": [{"finish_reason": "stop", "message": {"content": "<think>" + ("reasoning " * 40)}}]},
            )
        if model == "m2:free":
            # Closed think-only response -> empty -> fallback
            return _fake_response(
                200,
                {"choices": [{"finish_reason": "stop", "message": {"content": "<think>only internal thought</think>"}}]},
            )
        return _fake_response(
            200,
            {"choices": [{"finish_reason": "stop", "message": {"content": source}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    res = await formatter.format_with_llm(source, language="en", models=["m1:free", "m2:free", "m3:free"])
    assert res.error == ""
    assert res.model_used == "m3:free"
    assert attempted == ["m1:free", "m2:free", "m3:free"]
    assert "<think>" not in res.formatted_text

    # Repeated unclosed <think> tags must complete instantly in O(N) without GIL stall
    assert formatter._strip_thinking_blocks("<think>" * 5000) == ""
    assert formatter._strip_thinking_blocks("Visible text <think> literal tag") == "Visible text <think> literal tag"


def test_split_transcript_chunks_handles_headers_oversized_lines_and_blank_paragraphs():
    # 1. Consecutive blank lines never produce empty chunks
    blanks = "First paragraph here.\n\n\n\n\n\nSecond paragraph here.\n\n"
    chunks = formatter._split_transcript_chunks(blanks, max_chars=25)
    assert chunks == ["First paragraph here.", "Second paragraph here."]
    assert all(c.strip() and len(c) <= 25 for c in chunks)

    # 2. Oversized single-speaker monologue keeps speaker header attached to first slice & splits on boundaries
    monologue = (
        "🔵 Спикер 1 [00:00]\n"
        + "First sentence about architecture. Second sentence about database WAL mode. "
        + "Third sentence about deployment safety and monitoring."
    )
    mono_chunks = formatter._split_transcript_chunks(monologue, max_chars=95)
    assert len(mono_chunks) >= 2
    assert mono_chunks[0].startswith("🔵 Спикер 1 [00:00]\nFirst sentence")
    assert all(len(c) <= 95 for c in mono_chunks)
    assert "architecture." in " ".join(mono_chunks)
    assert "monitoring." in " ".join(mono_chunks)
    # No mid-word cuts (every word from original survives intact)
    assert formatter._word_retention_ratio(monologue, " ".join(mono_chunks)) == 1.0

    # 3. Single unbroken line without newlines or spaces falls back to hard cut <= max_chars
    unbroken = "x" * 250
    hard_chunks = formatter._split_transcript_chunks(unbroken, max_chars=100)
    assert [len(c) for c in hard_chunks] == [100, 100, 50]
    assert "".join(hard_chunks) == unbroken


async def test_format_with_llm_chunks_long_transcript_with_sticky_fallback_and_single_summary(
    monkeypatch,
):
    monkeypatch.setattr(formatter, "LONG_AUDIO_CHUNK_CHARS", 220)
    monkeypatch.setattr(formatter, "AUDIO_CHUNK_TARGET_CHARS", 160)

    p1 = "🔵 Спикер 1 [00:00]\n" + ("Первый длинный абзац созвона про план. " * 3).strip()
    p2 = "🟢 Спикер 2 [01:30]\n" + ("Второй длинный абзац про сроки и релиз. " * 3).strip()
    p3 = "🔵 Спикер 1 [03:00]\n" + ("Третий абзац с финальными договорённостями. " * 3).strip()
    long_text = f"{p1}\n\n{p2}\n\n{p3}"
    assert len(long_text) > 220

    calls: list[tuple[str, str]] = []

    def fake_post(self, url, headers=None, json=None):
        model = json["model"]
        prompt = json["messages"][0]["content"]
        calls.append((model, prompt))

        # Summary call uses AUDIO_SUMMARY_PROMPT
        if "underneath a summary heading that the bot already adds" in prompt:
            return _fake_response(
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "Обсудили план работ, сроки релиза и финальные договорённости."},
                        }
                    ]
                },
            )

        # First model fails on first chunk -> sticky fallback should prefer m2:free on remaining chunks
        if model == "m1:free":
            return _fake_response(503, text="rate limited")

        # Echo the chunk body from inside <transcript_...>
        start = prompt.index(">\n") + 2
        end = prompt.index("\n</transcript_")
        chunk_body = prompt[start:end]
        return _fake_response(
            200,
            {"choices": [{"finish_reason": "stop", "message": {"content": chunk_body}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    res = await formatter.format_with_llm(
        long_text,
        language="ru",
        duration_seconds=3600.0,
        models=["m1:free", "m2:free"],
    )

    assert res.error == ""
    assert res.model_used == "m2:free"
    assert res.formatted_text.startswith("📌 Краткое содержание:\nОбсудили план работ")
    assert p1 in res.formatted_text and p2 in res.formatted_text and p3 in res.formatted_text
    # Chunk calls must use chunk prompt (no per-chunk summary) and m1:free is only tried once!
    chunk_calls = [c for c in calls if "Do NOT add a summary block." in c[1]]
    assert len(chunk_calls) == 4  # chunk1(m1 fail, m2 ok) + chunk2(m2 ok) + chunk3(m2 ok)
    assert [m for m, _ in chunk_calls] == ["m1:free", "m2:free", "m2:free", "m2:free"]

    # Best-effort summary: if summary call fails, formatted chunks are still returned
    def fail_summary_only(self, url, headers=None, json=None):
        prompt = json["messages"][0]["content"]
        if "underneath a summary heading that the bot already adds" in prompt:
            return _fake_response(503, text="summary down")
        start = prompt.index(">\n") + 2
        end = prompt.index("\n</transcript_")
        return _fake_response(
            200,
            {"choices": [{"finish_reason": "stop", "message": {"content": prompt[start:end]}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", fail_summary_only)
    res_no_summary = await formatter.format_with_llm(
        long_text, language="ru", duration_seconds=3600.0, models=["m2:free"]
    )
    assert res_no_summary.error == ""
    assert res_no_summary.model_used == "m2:free"
    assert p1 in res_no_summary.formatted_text and p3 in res_no_summary.formatted_text
    assert "📌 Краткое содержание:" not in res_no_summary.formatted_text


async def test_chunked_translation_summary_timeout_and_midstream_failure_preservation(monkeypatch):
    monkeypatch.setattr(formatter, "LONG_AUDIO_CHUNK_CHARS", 180)
    monkeypatch.setattr(formatter, "AUDIO_CHUNK_TARGET_CHARS", 130)

    e1 = "🔵 Speaker 1 [00:00]\nWe agreed to ship the release candidate on Friday morning after final tests."
    e2 = "🟢 Speaker 2 [01:10]\nSounds great, I will verify the database migrations and update the dashboard."
    long_en = f"{e1}\n\n{e2}"
    assert len(long_en) > 180

    # 1. Chunked Russian translation accepts ~65% translated length, uses AUDIO_TRANSLATE_CHUNK_PROMPT,
    #    and prepends Russian summary heading even though source language is 'en'.
    seen_prompts = []

    def translate_post(self, url, headers=None, json=None):
        prompt = json["messages"][0]["content"]
        seen_prompts.append(prompt)
        if "underneath a summary heading that the bot already adds" in prompt:
            return _fake_response(
                200,
                {"choices": [{"finish_reason": "stop", "message": {"content": "Договорились о релизе в пятницу после тестов."}}]},
            )
        if "Speaker 1" in prompt:
            translated = "🔵 Спикер 1 [00:00]\nДоговорились выпустить релиз в пятницу утром."
        else:
            translated = "🟢 Спикер 2 [01:10]\nОтлично, проверю миграции базы и обновлю дашборд."
        return _fake_response(
            200, {"choices": [{"finish_reason": "stop", "message": {"content": translated}}]}
        )

    monkeypatch.setattr(httpx.Client, "post", translate_post)
    tr_res = await formatter.format_with_llm(
        long_en, language="en", duration_seconds=1800.0, target_language="ru", models=["m1:free"]
    )
    assert tr_res.error == ""
    assert tr_res.model_used == "m1:free"
    assert tr_res.formatted_text.startswith("📌 Краткое содержание:\nДоговорились о релизе")
    assert "выпустить релиз" in tr_res.formatted_text
    assert "проверю миграции" in tr_res.formatted_text
    chunk_prompts = [p for p in seen_prompts if "Translate this complete transcript section" in p]
    assert len(chunk_prompts) == 2

    # 2. Bounded summary timeout preserves already-formatted chunks instead of discarding them
    import time as _time

    monkeypatch.setattr(formatter, "AUDIO_SUMMARY_TIMEOUT", 0.05)

    def slow_summary_post(self, url, headers=None, json=None):
        prompt = json["messages"][0]["content"]
        if "underneath a summary heading that the bot already adds" in prompt:
            _time.sleep(0.2)
            return _fake_response(200, {"choices": [{"finish_reason": "stop", "message": {"content": "Late summary"}}]})
        start = prompt.index(">\n") + 2
        end = prompt.index("\n</transcript_")
        return _fake_response(200, {"choices": [{"finish_reason": "stop", "message": {"content": prompt[start:end]}}]})

    monkeypatch.setattr(httpx.Client, "post", slow_summary_post)
    timeout_sum_res = await formatter.format_with_llm(
        long_en, language="en", duration_seconds=1800.0, models=["m1:free"]
    )
    assert timeout_sum_res.error == ""
    assert timeout_sum_res.model_used == "m1:free"
    assert e1 in timeout_sum_res.formatted_text and e2 in timeout_sum_res.formatted_text

    # 3. Mid-stream failure (chunk 1 succeeds, chunk 2 exhausts all models) returns full raw source
    chunk_idx = 0

    def fail_second_chunk(self, url, headers=None, json=None):
        nonlocal chunk_idx
        chunk_idx += 1
        if chunk_idx == 1:
            prompt = json["messages"][0]["content"]
            start = prompt.index(">\n") + 2
            end = prompt.index("\n</transcript_")
            return _fake_response(200, {"choices": [{"finish_reason": "stop", "message": {"content": prompt[start:end]}}]})
        return _fake_response(503, text="upstream failed")

    monkeypatch.setattr(httpx.Client, "post", fail_second_chunk)
    mid_fail = await formatter.format_with_llm(
        long_en, language="en", duration_seconds=1800.0, models=["m1:free", "m2:free"]
    )
    assert mid_fail.model_used == "none"
    assert mid_fail.formatted_text == long_en
    assert mid_fail.error != ""
