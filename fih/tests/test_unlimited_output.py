import asyncio, json
import pytest
from fih.agent import Agent
from fih.storage import Store
from fih.console import command
from fih.tests.test_agent import Provider


def test_unlimited_budget_persists_and_reaches_native_provider(tmp_path):
    async def run():
        a = Agent(Store(tmp_path / "data"), tmp_path, provider=Provider(), profile="quiet")
        assert json.loads(await command(a, "/budget unlimited"))["effective"] == -1
        b = Agent(a.store, tmp_path, session=a.session, provider=Provider())
        events = [e async for e in b.run("Create answer.txt.")]
        assert events[-1]["status"] == "completed"
        assert b.provider.payloads and all(p["options"]["num_predict"] == -1 for p in b.provider.payloads)
        start = next(e for e in events if e["type"] == "start")
        assert start["output_reserve"] > 0 and start["generation_options"]["num_predict"] == -1
        assert start["estimated_input_tokens"] + start["output_reserve"] <= start["context_limit"]
        assert json.loads(await command(b, "/budget 12000"))["effective"] == 12000
        events = [e async for e in b.run("Reply with a short greeting", use_tools=False)]
        assert b.provider.payloads[-1]["options"]["num_predict"] == 12000

    asyncio.run(run())


def test_api_accepts_unlimited_but_rejects_invalid_token_values():
    from fih.app import ChatInput

    assert ChatInput(message="hello", max_tokens=-1).max_tokens == -1
    for value in (0, -2):
        with pytest.raises(ValueError):
            ChatInput(message="hello", max_tokens=value)


def test_timeout_during_thinking_retains_native_output_and_releases_job(tmp_path):
    class Slow(Provider):
        async def stream(self, payload, cancel):
            yield {"message": {"thinking": "Partial native thinking", "content": "Partial answer"}}
            await asyncio.sleep(10)

    async def run():
        a = Agent(Store(tmp_path / "data"), tmp_path, provider=Slow())
        a.timeout = 0.3
        events = [e async for e in a.run("A harmless calculation", use_tools=False, max_tokens=-1)]
        assert events[-1]["status"] == "time_limit" and not a.busy
        saved = a.history()[-1]
        assert saved["role"] == "assistant" and saved["content"] == "Partial answer"
        assert json.loads(saved["metadata_json"])["thinking"] == "Partial native thinking"
        assert a.jobs.get(a.job_id)["status"] == "waiting_for_input"

    asyncio.run(run())


def test_cancellation_during_slow_unload_releases_inference_ownership(tmp_path):
    class SlowUnload(Provider):
        async def stream(self, payload, cancel):
            yield {"message": {"content": "Partial answer"}}
            await cancel.wait()

        async def unload(self, model):
            await asyncio.sleep(10)

    async def run():
        a = Agent(Store(tmp_path / "data"), tmp_path, provider=SlowUnload())
        a.timeout = 0.3
        async for event in a.run("A benign task", use_tools=False):
            if event["type"] == "token":
                a.cancel()
        assert not a.busy and not a.manager.lock.locked()
        assert not a.manager.requests and not a.manager.active
        assert a.manager.backend_dirty

    asyncio.run(run())


def test_backend_timeout_does_not_claim_the_task_deadline_elapsed(tmp_path):
    class BackendTimeout(Provider):
        async def stream(self, payload, cancel):
            yield {"message": {"thinking": "Partial thought"}}
            raise TimeoutError("backend stalled")

    async def run():
        a = Agent(Store(tmp_path / "data"), tmp_path, provider=BackendTimeout(), timeout=300)
        events = [e async for e in a.run("A benign task", use_tools=False)]
        assert events[-1]["status"] == "failed"
        errors = " ".join(e.get("error", "") for e in events)
        assert "backend stalled" in errors and "after its 300s" not in errors

    asyncio.run(run())


def test_runtime_config_is_explicit_loopback_and_local_backends_share_lock(tmp_path, monkeypatch):
    from fih.runtime import OllamaProvider, InferenceManager
    from pathlib import Path

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("FIH_OLLAMA_URL", raising=False)
    monkeypatch.delenv("FORGE_OLLAMA_URL", raising=False)
    folder = tmp_path / ".config/fih"
    folder.mkdir(parents=True)
    (folder / "runtime.json").write_text('{"url":"http://127.0.0.1:11435"}')

    async def run():
        a = OllamaProvider()
        b = OllamaProvider("http://127.0.0.1:11434")
        assert a.url.endswith(":11435") and a.stream_timeout == 1800
        assert InferenceManager(a, tmp_path).lock_path == InferenceManager(b, tmp_path).lock_path
        await a.close()
        await b.close()

    asyncio.run(run())
    (folder / "runtime.json").write_text('{"url":"https://remote.example"}')
    with pytest.raises(ValueError, match="loopback"):
        OllamaProvider()


def test_provider_deadline_is_configurable_and_cancels_pending_read():
    from fih.runtime import OllamaProvider

    async def run():
        closed = []

        class Response:
            status_code = 200

            async def aiter_lines(self):
                yield '{"message":{"thinking":"partial"}}'
                await asyncio.sleep(10)

        class Context:
            async def __aenter__(self):
                return Response()

            async def __aexit__(self, *args):
                closed.append(True)

        class Client:
            def stream(self, *args, **kwargs):
                assert kwargs["timeout"].read == 0.05
                return Context()

        p = OllamaProvider("http://127.0.0.1:12345", stream_timeout=0.05)
        await p.client.aclose()
        p.client = Client()
        with pytest.raises(TimeoutError, match="0.05s"):
            async with asyncio.timeout(1):
                async for _ in p.stream({}, asyncio.Event()):
                    pass
        assert closed

    asyncio.run(run())
