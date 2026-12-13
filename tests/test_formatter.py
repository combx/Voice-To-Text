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
    # Audio > 40s instructs placing summary at the top
    assert "СНАЧАЛА напиши Краткое содержание" in sent_prompts[0]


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
    assert "В КОНЦЕ текста" in captured_prompts[0]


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
