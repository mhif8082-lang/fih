import asyncio
import pytest
from contextlib import suppress


def test_capacity_does_not_treat_vram_as_ram():
    from fih.hardware import estimate_capacity

    h = {
        "memory": {"total_bytes": 16 * 2**30, "available_bytes": 2 * 2**30},
        "gpus": [{"memory_total_bytes": 6 * 2**30, "memory_free_bytes": 5 * 2**30}],
    }
    result = estimate_capacity({"size": 13 * 2**30, "details": {"family": "gptoss"}}, h, 4096)
    assert result["classification"] == "impractical"
    assert result["system_required_bytes"] > h["memory"]["available_bytes"]


@pytest.mark.asyncio
async def test_expanded_context_still_requires_live_memory_admission(tmp_path, monkeypatch):
    import fih.runtime as runtime

    monkeypatch.setattr(
        runtime,
        "resources",
        lambda _: {"memory": {"total_bytes": 16 * 2**30, "available_bytes": 700 * 2**20}, "gpus": []},
    )

    class Provider:
        url = "http://127.0.0.1:12460"
        called = False

        async def get(self, path):
            return {"models": []}

        async def unload(self, name):
            pass

        async def stream(self, payload, cancel):
            self.called = True
            yield {"done": True}

    provider = Provider()
    manager = runtime.InferenceManager(provider, tmp_path)
    model = {"name": "fixture", "digest": "x", "size": 1, "capabilities": ["completion"]}
    with pytest.raises(RuntimeError, match="free RAM"):
        _ = [
            e
            async for e in manager.generate(
                "pressure",
                [
                    {"role": "system", "content": "required " * 400},
                    {"role": "user", "content": "Latest question"},
                ],
                [model],
                profile="quiet",
                max_tokens=256,
            )
        ]
    assert not provider.called


def test_router_pin_and_modality_are_enforced():
    from fih.runtime import choose_model

    models = [
        {
            "name": "text",
            "size": 100,
            "capabilities": ["completion"],
            "capacity": {"classification": "comfortable"},
        },
        {
            "name": "sight",
            "size": 200,
            "capabilities": ["completion", "vision"],
            "capacity": {"classification": "comfortable"},
        },
    ]
    assert choose_model(models, "vision", "auto")[0]["name"] == "sight"
    with pytest.raises(ValueError, match="vision"):
        choose_model(models, "vision", "text")
    with pytest.raises(ValueError, match="installed"):
        choose_model(models, "chat", "hosted:cloud")


def test_task_preference_resolves_installed_latest_alias():
    from fih.runtime import choose_model

    models = [
        {"name": "forge-qwen35-4b:latest", "size": 100, "capabilities": ["completion"]},
        {"name": "forge-gemma4-12b:latest", "size": 200, "capabilities": ["completion"]},
    ]
    model, reason = choose_model(models, "chat", "auto", {"chat": "forge-gemma4-12b:latest"})
    assert model["name"] == "forge-gemma4-12b:latest"


def test_context_keeps_current_question_and_bounds_history():
    from fih.runtime import budget_messages

    messages = [
        {"role": "user", "content": "x" * 8000},
        {"role": "assistant", "content": "y" * 8000},
        {"role": "user", "content": "Current question"},
    ]
    trimmed, info = budget_messages(messages, 2048, 256)
    assert trimmed[-1]["content"] == "Current question"
    assert info["dropped_messages"] > 0
    with pytest.raises(ValueError, match="context"):
        budget_messages([{"role": "user", "content": "a" * 30000}], 2048, 256)


def test_provider_refuses_nonlocal_url():
    from fih.runtime import OllamaProvider

    with pytest.raises(ValueError, match="loopback"):
        OllamaProvider("https://hosted.example.com")


def test_retrieval_evidence_fits_profile_without_losing_current_question():
    from fih.runtime import fit_evidence, budget_messages

    sources = [
        {"id": i, "filename": "report.txt", "text": "known evidence " * 100, "page": 1} for i in range(4)
    ]
    system, used = fit_evidence("Answer accurately.", "What happened?", sources, 2048, 512)
    bounded, info = budget_messages(
        [{"role": "system", "content": system}, {"role": "user", "content": "What happened?"}], 2048, 512
    )
    assert used and len(used) < 4
    assert bounded[-1]["content"] == "What happened?"
    assert "[source:0]" in system
    assert "[source:3]" not in system


@pytest.mark.asyncio
async def test_disconnect_closes_backend_and_unloads_before_unlock(tmp_path):
    from fih.runtime import InferenceManager

    class Provider:
        url = "http://127.0.0.1:12444"
        closed = False
        unloaded = False

        async def get(self, path):
            return {"models": []}

        async def unload(self, model):
            assert self.closed
            assert manager.lock.locked()
            self.unloaded = True

        async def stream(self, payload, cancel):
            try:
                yield {"message": {"content": "first"}}
                await asyncio.sleep(30)
            finally:
                self.closed = True

    p = Provider()
    manager = InferenceManager(p, tmp_path)
    model = {"name": "local", "size": 1024, "digest": "test", "capabilities": ["completion"]}
    events = manager.generate("disconnect", [{"role": "user", "content": "hi"}], [model], pin="local")
    assert (await anext(events))["type"] == "start"
    assert (await anext(events))["type"] == "token"
    await events.aclose()
    assert p.closed and p.unloaded
    assert not manager.lock.locked()


@pytest.mark.asyncio
async def test_inference_slot_serializes_distinct_managers(tmp_path):
    from fih.runtime import InferenceManager

    class Provider:
        url = "http://127.0.0.1:12445"

    first = InferenceManager(Provider(), tmp_path / "one")
    second = InferenceManager(Provider(), tmp_path / "two")
    entered = asyncio.Event()

    async def wait_for_slot():
        async with second.slot():
            entered.set()

    async with first.slot():
        waiter = asyncio.create_task(wait_for_slot())
        await asyncio.sleep(0.08)
        assert not entered.is_set()
    await asyncio.wait_for(waiter, 1)
    assert entered.is_set()


@pytest.mark.asyncio
async def test_memory_pressure_cancels_unloads_and_recovers(tmp_path, monkeypatch):
    import fih.runtime as runtime

    healthy = {
        "memory": {"total_bytes": 16 * 2**30, "available_bytes": 10 * 2**30, "used_bytes": 6 * 2**30},
        "gpus": [],
    }
    low = {
        "memory": {"total_bytes": 16 * 2**30, "available_bytes": 256 * 2**20, "used_bytes": 15 * 2**30},
        "gpus": [],
    }
    snapshots = iter([healthy, low, healthy, healthy])
    monkeypatch.setattr(runtime, "resources", lambda _: next(snapshots))

    class Provider:
        url = "http://127.0.0.1:12448"
        unloaded = 0

        async def get(self, path):
            return {"models": []}

        async def unload(self, model):
            self.unloaded += 1

        async def stream(self, payload, cancel):
            yield {"message": {"content": "token"}}
            if not cancel.is_set():
                yield {"done": True, "eval_count": 1, "eval_duration": 1000000000}

    p = Provider()
    manager = runtime.InferenceManager(p, tmp_path)
    model = {"name": "fixture", "size": 1024, "digest": "pressure-test", "capabilities": ["completion"]}
    first = [
        event async for event in manager.generate("pressure", [{"role": "user", "content": "hi"}], [model])
    ]
    assert any(e["type"] == "error" and "memory" in e["error"] for e in first)
    assert any(e["type"] == "cancelled" for e in first)
    assert p.unloaded == 1 and not manager.lock.locked()
    second = [
        event async for event in manager.generate("recovery", [{"role": "user", "content": "hi"}], [model])
    ]
    assert any(e["type"] == "done" for e in second)


@pytest.mark.asyncio
async def test_provider_cancels_before_headers_arrive():
    from fih.runtime import OllamaProvider

    entered = asyncio.Event()
    stopped = asyncio.Event()

    class Context:
        async def __aenter__(self):
            entered.set()
            try:
                await asyncio.sleep(30)
            finally:
                stopped.set()

        async def __aexit__(self, *args):
            pass

    class Client:
        def stream(self, *args, **kwargs):
            return Context()

        async def aclose(self):
            pass

    provider = OllamaProvider("http://127.0.0.1:12449")
    await provider.client.aclose()
    provider.client = Client()
    cancel = asyncio.Event()

    async def consume():
        return [event async for event in provider.stream({}, cancel)]

    task = asyncio.create_task(consume())
    await entered.wait()
    cancel.set()
    assert await asyncio.wait_for(task, 1) == []
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_auto_route_falls_back_when_preferred_model_exceeds_headroom(tmp_path, monkeypatch):
    import fih.runtime as runtime

    current = {
        "memory": {"total_bytes": 16 * 2**30, "available_bytes": 5 * 2**30, "used_bytes": 11 * 2**30},
        "gpus": [{"memory_total_bytes": 6 * 2**30, "memory_free_bytes": 6 * 2**30, "memory_used_bytes": 0}],
    }
    monkeypatch.setattr(runtime, "resources", lambda _: current)

    class Provider:
        url = "http://127.0.0.1:12450"

        async def get(self, path):
            return {"models": []}

        async def unload(self, model):
            pass

        async def stream(self, payload, cancel):
            yield {"done": True, "eval_count": 0}

    models = [
        {
            "name": "forge-gemma4-12b:latest",
            "size": 8 * 2**30,
            "digest": "large",
            "capabilities": ["completion"],
        },
        {
            "name": "forge-qwen35-4b:latest",
            "size": 3 * 2**30,
            "digest": "small",
            "capabilities": ["completion"],
        },
    ]
    manager = runtime.InferenceManager(Provider(), tmp_path)
    result = [
        e
        async for e in manager.generate(
            "fallback", [{"role": "user", "content": "hi"}], models, task="reasoning"
        )
    ]
    assert result[0]["model"] == "forge-qwen35-4b:latest"
    assert "headroom" in result[0]["reason"].lower()


def test_tool_schema_reservation_and_old_round_compaction():
    from fih.runtime import budget_messages

    msgs = [
        {"role": "system", "content": "Instructions"},
        {"role": "user", "content": "Keep this task"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "old"}}}],
        },
        {"role": "tool", "content": "x" * 3000},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "shell", "arguments": {"command": "tests"}}}],
        },
        {"role": "tool", "content": "PASSED"},
    ]
    kept, meta = budget_messages(msgs, 2048, 512, tool_tokens=400, compact_tools=True)
    assert kept[-2:] == msgs[-2:]
    assert any(m["role"] == "user" and "Keep this task" in m["content"] for m in kept)
    assert meta["tool_schema_tokens"] == 400 and meta["compacted_tool_messages"] == 2
    assert meta["estimated_input_tokens"] + 512 + 128 <= 2048


def test_measured_capacity_is_tied_to_exact_hardware_and_context():
    from fih.hardware import estimate_capacity

    hw = {
        "memory": {"available_bytes": 10 * 2**30},
        "gpus": [{"name": "fixture GPU", "memory_total_bytes": 6 * 2**30}],
    }
    model = {
        "size": 12 * 2**30,
        "measured_capacity": {
            "gpu_name": "fixture GPU",
            "vram_bytes": 6 * 2**30,
            "max_context": 8192,
            "native_host_bytes": 6 * 2**30,
            "native_gpu_bytes": 5 * 2**30,
            "evidence": "fixture",
        },
    }
    fit = estimate_capacity(model, hw, 8192)
    assert fit["classification"] == "marginal" and fit["calibration_evidence"] == "fixture"
    assert estimate_capacity(model, hw, 16384)["estimate"]


def test_pin_accepts_discovered_alias_of_deduplicated_artifact():
    from fih.runtime import choose_model

    row = {
        "name": "canonical",
        "aliases": ["canonical", "requested"],
        "digest": "same",
        "capabilities": ["completion"],
    }
    chosen, _ = choose_model([row], pin="requested")
    assert chosen["name"] == "requested" and chosen["digest"] == "same"


def test_known_invalid_artifact_stays_visible_but_cannot_be_routed():
    from fih.runtime import choose_model

    broken = {
        "name": "broken",
        "capabilities": ["completion"],
        "size": 1,
        "generation_blocked_reason": "Invalid native parser; retained for provenance",
    }
    good = {"name": "good", "capabilities": ["completion"], "size": 2}
    assert choose_model([broken, good])[0]["name"] == "good"
    with pytest.raises(ValueError, match="Invalid native parser"):
        choose_model([broken, good], pin="broken")


def test_reasoning_controls_report_actual_native_effort_and_unavailable_models():
    from fih.runtime import reasoning_control

    boolean = {
        "name": "qwen",
        "capabilities": ["thinking"],
        "thinking": {"values": [False, True], "default": True},
    }
    levels = {
        "name": "gpt-oss",
        "capabilities": ["thinking"],
        "thinking": {"values": ["low", "medium", "high"], "default": "medium"},
    }
    assert reasoning_control(boolean, "auto")["effective"] is True
    assert reasoning_control(levels, "high")["effective"] == "high"
    compatibility = reasoning_control(levels, False)
    assert compatibility["effective"] == "low" and "cannot be disabled" in compatibility["note"]
    assert reasoning_control({"name": "coder", "capabilities": ["completion"]}, "auto")["supported"] is False
    with pytest.raises(ValueError, match="supports"):
        reasoning_control(boolean, "high")


def test_auto_tool_route_skips_models_without_native_tools():
    from fih.runtime import choose_model

    models = [
        {"name": "forge-gemma4-12b:latest", "size": 1, "capabilities": ["completion"]},
        {"name": "tool-model", "size": 2, "capabilities": ["completion", "tools"]},
    ]
    assert choose_model(models, "reasoning", required_capabilities=("tools",))[0]["name"] == "tool-model"
    with pytest.raises(ValueError, match="tools"):
        choose_model(models, pin=models[0]["name"], required_capabilities=("tools",))


@pytest.mark.asyncio
async def test_adaptive_context_respects_model_ceiling_and_reports_breakdown(tmp_path):
    from fih.runtime import InferenceManager

    class Provider:
        url = "http://127.0.0.1:12468"
        streamed = False

        async def get(self, path):
            return {"models": []}

        async def unload(self, model):
            pass

        async def stream(self, payload, cancel):
            self.streamed = True
            yield {"done": True}

    p = Provider()
    m = InferenceManager(p, tmp_path)
    model = {
        "name": "tiny-context",
        "size": 1,
        "digest": "d",
        "capabilities": ["completion"],
        "details": {"context_length": 1024},
    }
    with pytest.raises(ValueError, match="1024") as err:
        [
            e
            async for e in m.generate(
                "small-context",
                [{"role": "system", "content": "x" * 2500}, {"role": "user", "content": "keep me"}],
                [model],
                profile="quiet",
            )
        ]
    assert "instructions" in str(err.value).lower() and "reserve" in str(err.value).lower()
    assert not p.streamed


@pytest.mark.asyncio
async def test_stream_exposes_reasoning_configuration_separately_from_native_output(tmp_path):
    from fih.runtime import InferenceManager

    class Provider:
        url = "http://127.0.0.1:12460"

        async def get(self, path):
            return {"models": []}

        async def unload(self, model):
            pass

        async def stream(self, payload, cancel):
            assert payload["think"] == "high"
            yield {"message": {"thinking": "Runtime-provided reasoning.", "content": "Answer"}}
            yield {"done": True, "eval_count": 2, "eval_duration": 1000000}

    model = {
        "name": "gpt-oss-test",
        "size": 1,
        "digest": "test",
        "capabilities": ["completion", "thinking"],
        "thinking": {"values": ["low", "medium", "high"], "default": "medium"},
    }
    rows = [
        r
        async for r in InferenceManager(Provider(), tmp_path).generate(
            "reasoning", [{"role": "user", "content": "Hi"}], [model], think="high"
        )
    ]
    assert rows[0]["reasoning"]["effective"] == "high"
    assert next(r for r in rows if r["type"] == "thinking")["model"] == "gpt-oss-test"
    assert rows[-1]["metrics"]["reasoning"]["effective"] == "high"


@pytest.mark.asyncio
async def test_admission_waits_for_vram_to_be_released_after_unload(tmp_path, monkeypatch):
    import fih.runtime as runtime

    total = 6 * 2**30
    readings = iter([1 * 2**30, 1 * 2**30, 5.9 * 2**30, 5.9 * 2**30])
    monkeypatch.setattr(
        runtime,
        "resources",
        lambda _: {
            "memory": {"available_bytes": 10 * 2**30},
            "gpus": [{"memory_total_bytes": total, "memory_free_bytes": int(next(readings))}],
        },
    )
    manager = runtime.InferenceManager(type("P", (), {"url": "http://127.0.0.1:12462"})(), tmp_path)
    settled = await manager._settled_resources(runtime.resources(tmp_path), interval=0)
    assert settled["gpus"][0]["memory_free_bytes"] >= 5 * 2**30
    assert (await manager._settled_resources({"memory": {}, "gpus": []}, interval=0))["gpus"] == []
