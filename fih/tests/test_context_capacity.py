"""Benign regressions for long requests, native limits and CLI context settings."""

import copy
import json
import pytest
from fih.runtime import plan_context, ContextBudgetError
from fih.hardware import estimate_capacity

MODEL = {
    "name": "fixture",
    "digest": "context-test",
    "size": 1,
    "capabilities": ["completion", "tools"],
    "details": {"family": "qwen35", "context_length": 131072},
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create a selected file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            },
        },
    }
]


def exchange():
    return [
        {"role": "system", "content": "Follow the current request. " * 90},
        {"role": "user", "content": "Write the supplied benign documentation and verify it."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "write-doc",
                    "function": {
                        "name": "write_file",
                        "arguments": {"path": "guide.txt", "content": "Example documentation. " * 850},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "write-doc",
            "tool_name": "write_file",
            "content": '{"written":true}',
        },
    ]


def test_thirteen_thousand_token_exchange_grows_beyond_old_ceiling():
    messages = exchange()
    before = copy.deepcopy(messages)
    bounded, budget = plan_context(messages, MODEL, "maximum", -1, TOOLS)
    assert budget["context_limit"] == 16384
    assert budget["estimated_input_tokens"] + budget["output_reserve"] + 128 <= 16384
    assert bounded[1:] == messages[1:] and messages == before
    assert budget["compacted_tool_messages"] == 0


def test_auto_expands_before_discarding_completed_history():
    messages = [
        {"role": "user", "content": "An earlier technical explanation. " * 600},
        {"role": "assistant", "content": "Completed example."},
        {"role": "user", "content": "Compare with my earlier request."},
    ]
    bounded, budget = plan_context(messages, MODEL, "maximum", 512)
    assert budget["context_limit"] > 8192
    assert budget["dropped_messages"] == 0
    assert bounded[-1] == messages[-1]


def test_explicit_context_and_native_ceiling():
    _, budget = plan_context(
        [{"role": "user", "content": "Hello"}], MODEL, "quiet", 256, context_window=65536
    )
    assert budget["context_limit"] == 65536
    with pytest.raises(ValueError, match="native"):
        plan_context(
            exchange(), dict(MODEL, details={"context_length": 8192}), "maximum", 512, context_window=16384
        )
    with pytest.raises(ContextBudgetError):
        plan_context(exchange(), dict(MODEL, details={}), "maximum", 512, TOOLS)


def test_large_context_counts_cache_spilling_outside_vram():
    hardware = {
        "memory": {"available_bytes": 10 * 2**30},
        "gpus": [{"memory_total_bytes": 6 * 2**30, "memory_free_bytes": 6 * 2**30}],
    }
    estimate = estimate_capacity(dict(MODEL, size=3 * 2**30), hardware, 262144)
    assert estimate["classification"] == "impractical"
    assert estimate["system_required_bytes"] > 10 * 2**30


def test_capacity_respects_vram_used_by_other_applications():
    hardware = {
        "memory": {"available_bytes": 4 * 2**30},
        "gpus": [{"memory_total_bytes": 6 * 2**30, "memory_free_bytes": 512 * 2**20}],
    }
    assert estimate_capacity(dict(MODEL, size=3 * 2**30), hardware, 32768)["classification"] == "impractical"


@pytest.mark.asyncio
async def test_context_selection_persists_and_reaches_provider(tmp_path, stable_inference_resources):
    from fih.agent import Agent
    from fih.storage import Store
    from fih.console import command
    from fih.tests.test_agent import Provider

    class LongContext(Provider):
        async def models(self):
            return [MODEL]

    store = Store(tmp_path / "data")
    agent = Agent(store, tmp_path, provider=LongContext())
    result = json.loads(await command(agent, "/context 32768"))
    assert result["context"]["requested"] == 32768
    resumed = Agent(store, tmp_path, session=agent.session, provider=LongContext())
    events = [e async for e in resumed.run("Create answer.txt with the stated benign text.")]
    assert events[-1]["status"] == "completed", events
    assert all(p["options"]["num_ctx"] == 32768 for p in resumed.provider.payloads)
    assert json.loads(await command(resumed, "/context auto"))["context"]["requested"] == "auto"


@pytest.mark.asyncio
async def test_oversized_request_reports_current_budget_in_error_event(tmp_path):
    from fih.agent import Agent
    from fih.storage import Store
    from fih.tests.test_agent import Provider

    agent = Agent(Store(tmp_path / "data"), tmp_path, provider=Provider())
    events = [e async for e in agent.run("Benign specification. " * 1000, use_tools=False)]
    error = next(e for e in events if e["type"] == "error")
    assert error["context_budget"]["required_tokens"] > 8192
    assert error["context_budget"]["context_limit"] == 8192
    assert not agent.provider.payloads


def test_context_cli_and_api_validation():
    from fih.__main__ import parser
    from fih.app import ChatInput

    assert parser().parse_args(["ask", "Hello", "--context", "32768"]).context == 32768
    assert ChatInput(message="Hello", context=65536).context == 65536
    for invalid in [True, 0, -1, "unlimited", 1_000_000, 4096.5]:
        with pytest.raises(ValueError):
            ChatInput(message="Hello", context=invalid)


@pytest.mark.asyncio
async def test_auto_compacts_old_history_when_larger_cache_cannot_fit(tmp_path, monkeypatch):
    import fih.runtime as runtime
    from fih.tests.test_agent import Provider

    hardware = {"memory": {"available_bytes": int(5.5 * 2**30), "used_bytes": 2**30}, "gpus": []}
    monkeypatch.setattr(runtime, "resources", lambda _: hardware)

    class Answer(Provider):
        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            yield {"message": {"content": "Hello"}}
            yield {"done": True}

    provider = Answer()
    model = dict(MODEL, size=2**30)
    messages = [
        {"role": "user", "content": "Prior completed explanation. " * 1800},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "Current question: say hello."},
    ]
    events = [
        e
        async for e in runtime.InferenceManager(provider, tmp_path).generate(
            "low-ram", messages, [model], pin="fixture", profile="maximum", max_tokens=512
        )
    ]
    assert provider.payloads[-1]["options"]["num_ctx"] <= 16384
    assert provider.payloads[-1]["messages"][-1] == messages[-1]
    assert next(e for e in events if e["type"] == "start")["dropped_messages"] > 0


@pytest.mark.asyncio
async def test_auto_routes_to_model_that_can_fit_current_request(tmp_path, monkeypatch):
    import fih.runtime as runtime
    from fih.tests.test_agent import Provider

    monkeypatch.setattr(
        runtime,
        "resources",
        lambda _: {"memory": {"available_bytes": 12 * 2**30, "used_bytes": 2**30}, "gpus": []},
    )

    class Answer(Provider):
        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            yield {"message": {"content": "Hello"}}
            yield {"done": True}

    small = dict(MODEL, name="forge-gemma4-12b:latest", digest="short", details={"context_length": 8192})
    large = dict(MODEL, name="forge-qwen35-4b:latest", digest="long")
    p = Answer()
    manager = runtime.InferenceManager(p, tmp_path)
    events = [
        e
        async for e in manager.generate(
            "native-fit",
            exchange(),
            [small, large],
            task="reasoning",
            profile="maximum",
            max_tokens=512,
            tools=TOOLS,
        )
    ]
    assert p.payloads[-1]["model"] == large["name"]
    assert p.payloads[-1]["options"]["num_ctx"] > 8192
    assert "context" in events[0]["reason"].lower()


@pytest.mark.asyncio
async def test_context_slash_change_clears_stale_ui_totals(tmp_path):
    from fih.terminal import ForgeTerminal
    from fih.agent import Agent
    from fih.storage import Store
    from fih.tests.test_agent import Provider

    app = ForgeTerminal(Agent(Store(tmp_path / "data"), tmp_path, provider=Provider()))
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause(0.15)
        app.context_used = 12917
        app.context_limit = 8192
        app.context_required = True
        await app.submit("/context 32768")
        assert app.context_used is None and app.context_limit is None
        assert not app.context_required


def test_model_guide_reports_new_context_policy():
    from fih.model_guidance import describe

    guide = describe(MODEL)
    assert guide["practical_context_ceiling"] == 32768
    assert "explicit" in guide["context_note"].lower()
    assert describe(dict(MODEL, details={"context_length": 4096}))["practical_context_ceiling"] == 4096


def test_api_context_error_preserves_structured_accounting(tmp_path):
    from fastapi.testclient import TestClient
    from fih.app import create_app
    from fih.tests.test_agent import Provider

    class Local(Provider):
        async def health(self):
            return {"online": True, "version": "fixture"}

    p = Local()
    app = create_app(tmp_path, provider=p)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/chat", json={"message": "Benign specification. " * 1000, "knowledge": False}
        )
        events = [json.loads(line) for line in response.text.splitlines()]
        error = next(e for e in events if e["type"] == "error")
        assert error["context_budget"]["required_tokens"] > 8192
        assert not p.payloads


def test_api_explicit_context_reaches_actual_provider_payload(tmp_path, stable_inference_resources):
    from fastapi.testclient import TestClient
    from fih.app import create_app
    from fih.tests.test_agent import Provider

    class Local(Provider):
        async def health(self):
            return {"online": True, "version": "fixture"}

        async def models(self):
            return [MODEL]

        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            yield {"message": {"content": "Hello"}}
            yield {"done": True, "done_reason": "stop"}

    p = Local()
    app = create_app(tmp_path, provider=p)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/chat", json={"message": "Say hello", "context": 32768, "knowledge": False}
        )
        events = [json.loads(line) for line in response.text.splitlines()]
        assert events[-1]["status"] == "completed"
        assert p.payloads[-1]["options"]["num_ctx"] == 32768
