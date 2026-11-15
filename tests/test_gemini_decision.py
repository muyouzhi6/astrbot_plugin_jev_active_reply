import json
from dataclasses import replace

import pytest
from aiohttp import web

from ..client import Adapter, DecisionError, JevClient, normalize_decisions_url
from ..policy import FRESHNESS_QUESTIONS, NATURAL_QUESTIONS, QUESTIONS, REVIEW_QUESTIONS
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
