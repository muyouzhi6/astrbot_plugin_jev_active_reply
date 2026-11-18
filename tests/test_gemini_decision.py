import json
from dataclasses import replace

import pytest
from aiohttp import web

from ..client import Adapter, DecisionError, JevClient, normalize_decisions_url
from ..policy import (
    FRESHNESS_QUESTIONS,
    NATURAL_QUESTIONS,
    QUESTIONS,
    REVIEW_QUESTIONS,
    calibrate_threshold,
    decide,
    fit_state,
    natural_decide,
)
from ..settings import ConfigView


@pytest.mark.parametrize(
    ("address", "expected"),
    [
        ("https://example.test", "https://example.test/v1beta/decisions"),
        (
            "https://example.test/proxy/v1beta/",
            "https://example.test/proxy/v1beta/decisions",
        ),
        (
            "https://example.test/v1beta/decisions",
            "https://example.test/v1beta/decisions",
        ),
    ],
)
def test_decisions_url(address, expected):
    assert normalize_decisions_url(address) == expected


@pytest.mark.parametrize(
    "address",
    [
        "",
        "http://example.test",
        "https://user:pass@example.test",
        "https://example.test?key=x",
        "https://example.test:0",
    ],
)
def test_decisions_url_rejects_unsafe_addresses(address):
    with pytest.raises(ValueError):
        normalize_decisions_url(address)


@pytest.mark.parametrize(
    "questions", [QUESTIONS, NATURAL_QUESTIONS, REVIEW_QUESTIONS, FRESHNESS_QUESTIONS]
)
def test_google_contract_preserves_state_and_question_semantics(questions):
    state = {"bot_persona": "喜欢开玩笑", "messages": [{"text": "你好"}]}
    adapter = Adapter.create("gemini_decision", {"endpoint": "https://example.test"})
    payload = adapter.encode(state, questions)
    assert payload["model"] == "gemini-decision-1"
    assert json.loads(payload["input"]) == state
    assert set(payload) == {"model", "input", "questions"}
    for name, original in questions.items():
        actual = payload["questions"][name]
        assert actual["type"] == "noul"
        assert actual["instructions"] == original["instructions"]
        assert actual["criteria"] == {
            "true_description": original["criteria"]["true"],
            "false_description": original["criteria"]["false"],
        }
    assert "true" in next(iter(questions.values()))["criteria"]


def test_gemini_configuration_is_independent_and_migrates():
    config = ConfigView(
        {
            "relay_mode": "gemini_decision",
            "gemini_decision": {"endpoint": "", "keys": []},
        }
    )
    assert config["relay_mode"] == "gemini_decision"
    client = JevClient(config)
    assert not client.pools
    assert client.config_errors == ["gemini_decision"]


@pytest.mark.asyncio
async def test_decision_http_auth_rotation_and_response():
    calls = []

    async def handler(request):
        body = await request.json()
        calls.append(
            (
                request.path,
                request.headers.get("x-goog-api-key"),
                request.headers.get("Authorization"),
                body,
            )
        )
        return web.json_response(
            {
                "answers": {
                    name: {"type": "noul", "noul": 0.73, "confidence": 0.8}
                    for name in body["questions"]
                },
                "usage": {"total_input_tokens": 15, "total_output_tokens": 0},
            }
        )

    app = web.Application()
    app.router.add_post("/v1beta/decisions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    client = JevClient(
        {
            "relay_mode": "gemini_decision",
            "gemini_decision": {
                "endpoint": "https://example.test",
                "keys": ["key-a", "key-b"],
            },
        }
    )
    pool = client.pools["gemini_decision"]
    pool.adapter = replace(
        pool.adapter, endpoint=f"http://127.0.0.1:{port}/v1beta/decisions"
    )
    try:
        for questions in (
            QUESTIONS,
            NATURAL_QUESTIONS,
            REVIEW_QUESTIONS,
            FRESHNESS_QUESTIONS,
        ):
            result = await client.evaluate({"text": "你好"}, questions)
            assert result["channel"] == "gemini_decision"
            assert result["model"] == "gemini-decision-1"
            assert set(result["values"].values()) == {0.73}
        assert [call[1] for call in calls] == ["key-a", "key-b", "key-a", "key-b"]
        assert all(call[0] == "/v1beta/decisions" and call[2] is None for call in calls)
        assert json.loads(calls[0][3]["input"])["text"] == "你好"
    finally:
        await client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_decision_rejects_bad_response_without_replaying():
    calls = []

    async def transport(endpoint, key, payload):
        calls.append((endpoint, key))
        return 200, {}, {"answers": {"reply_now": {"type": "noul", "noul": 1.5}}}

    client = JevClient(
        {
            "relay_mode": "gemini_decision",
            "gemini_decision": {
                "endpoint": "https://example.test",
                "keys": ["key-a", "key-b"],
            },
        },
        transport,
    )
    with pytest.raises(DecisionError, match="invalid_probability"):
        await client.evaluate({}, NATURAL_QUESTIONS)
    assert len(calls) == 1
    assert client.pools["gemini_decision"].active == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary", "expected"),
    [("nanbei", "gemini_decision"), ("gemini_decision", "nanbei")],
)
async def test_fallback_uses_the_selected_channels_protocol(primary, expected):
    calls = []

    async def transport(endpoint, key, payload):
        calls.append((endpoint, key, payload))
        return 200, {}, {"answers": {"reply_now": {"type": "noul", "noul": 0.7}}}

    client = JevClient(
        {
            "relay_mode": primary,
            "allow_channel_fallback": True,
            "nanbei": {"keys": ["nanbei-key"] if expected == "nanbei" else []},
            "gemini_decision": {
                "endpoint": "https://example.test",
                "keys": ["gemini-key"] if expected == "gemini_decision" else [],
            },
        },
        transport,
    )
    result = await client.evaluate({"text": "hello"}, NATURAL_QUESTIONS)
    assert result["channel"] == expected
    endpoint, key, payload = calls[0]
    if expected == "gemini_decision":
        assert endpoint.endswith("/v1beta/decisions")
        assert key == "gemini-key"
        assert "input" in payload and "state" not in payload
    else:
        assert endpoint.endswith("/v1/systemone")
        assert key == "nanbei-key"
        assert "state" in payload and "input" not in payload


@pytest.mark.asyncio
async def test_nanbei_gemini_preset_works_with_key_only():
    seen = []

    async def transport(endpoint, key, payload):
        seen.append((endpoint, key, payload))
        return 200, {}, {"answers": {"reply_now": {"type": "noul", "noul": 0.55}}}

    config = ConfigView(
        {
            "relay_mode": "nanbei_gemini",
            "nanbei_gemini": {"keys": ["sk-nanbei-gd"]},
        }
    )
    client = JevClient(config, transport=transport)
    try:
        result = await client.evaluate({"text": "续聊"}, NATURAL_QUESTIONS)
        assert result["channel"] == "nanbei_gemini"
        assert result["model"] == "gemini-decision-1"
        assert result["values"]["reply_now"] == 0.55
        endpoint, key, payload = seen[0]
        assert endpoint == "https://hajimi.165201.xyz/v1beta/decisions"
        assert key == "sk-nanbei-gd"
        assert payload["model"] == "gemini-decision-1"
        assert "input" in payload and "state" not in payload
    finally:
        await client.close()


def test_existing_nanbei_decisions_config_migrates_into_preset():
    active = ConfigView(
        {
            "relay_mode": "gemini_decision",
            "gemini_decision": {
                "endpoint": "https://hajimi.165201.xyz",
                "keys": ["sk-site-gd"],
                "model": "gemini-decision-1",
            },
        }
    )
    assert active["relay_mode"] == "nanbei_gemini"
    assert active["nanbei_gemini"]["keys"] == ["sk-site-gd"]

    standby = ConfigView(
        {
            "relay_mode": "nanbei",
            "nanbei": {"keys": ["sk-site-jev"]},
            "gemini_decision": {
                "endpoint": "https://hajimi.165201.xyz/v1beta/decisions",
                "keys": ["sk-site-gd"],
                "model": "gemini-decision-1",
            },
        }
    )
    assert standby["relay_mode"] == "nanbei"
    assert standby["nanbei_gemini"]["keys"] == ["sk-site-gd"]


def test_gemini_channel_calibrates_thresholds_automatically():
    tuning = {"natural_reply_threshold": 0.6}
    assert calibrate_threshold(0.7, "nanbei") == 0.7
    assert calibrate_threshold(0.7, "nanbei_gemini") == 0.48
    assert not natural_decide({"reply_now": 0.55}, "quiet", tuning, "nanbei").speak
    assert natural_decide({"reply_now": 0.55}, "quiet", tuning, "nanbei_gemini").speak
    assert not natural_decide(
        {"reply_now": 0.35}, "quiet", tuning, "nanbei_gemini"
    ).speak

    classic_scores = {
        "addressed": 0.67,
        "continuation": 0.85,
        "worthwhile": 0.45,
        "intrusive": 0.39,
    }
    assert not decide(classic_scores, True, 0, "quiet", {}, "nanbei").speak
    verdict = decide(classic_scores, True, 0, "quiet", {}, "nanbei_gemini")
    assert verdict.speak and verdict.reason == "topic_continuation"


def test_nanbei_gemini_403_uses_temporary_site_backoff():
    adapter = Adapter.create("nanbei_gemini", {})
    code, cooldown, shared = adapter.classify(
        403, {"error": {"code": "site_request_rejected"}}, {}
    )
    assert code == "site_access_or_balance"
    assert cooldown == 60 and shared is True


def test_fit_state_accounts_for_gemini_json_input_escaping():
    config = {"relay_mode": "nanbei_gemini", "request_byte_budget": 8000}
    rows = [
        {"sender_name": "群友", "content": ('"' * 120) + ("话" * 80)} for _ in range(30)
    ]
    packed = fit_state(
        {
            "bot_persona": "设" * 200,
            "recent_conversation": rows,
            "target_message": {"content": "在吗"},
            "truncated": False,
        },
        NATURAL_QUESTIONS,
        config,
    )
    encoded = Adapter.create("nanbei_gemini", {}).encode(packed, NATURAL_QUESTIONS)
    assert len(json.dumps(encoded, ensure_ascii=False).encode("utf-8")) <= 8000
