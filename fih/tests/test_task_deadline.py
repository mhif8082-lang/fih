import asyncio
import pytest
from fih.agent import Agent
from fih.storage import Store
from fih.__main__ import parser
from fih.tests.test_agent import Provider


def test_interactive_default_has_no_wall_clock_deadline(tmp_path):
    assert parser().parse_args(["tui"]).timeout == 0
    a = Agent(Store(tmp_path / "data"), tmp_path, provider=Provider())
    assert a.timeout is None
    assert "remaining_seconds" in a.system_prompt(False)


@pytest.mark.asyncio
async def test_unlimited_task_remains_cancellable(tmp_path):
    class Slow(Provider):
        async def stream(self, payload, cancel):
            yield {"message": {"content": "Partial answer"}}
            await cancel.wait()

    a = Agent(Store(tmp_path / "data"), tmp_path, provider=Slow(), timeout=0)
    assert a.timeout is None
    async with asyncio.timeout(3):
        events = []
        async for e in a.run("A benign request", use_tools=False):
            events.append(e)
            if e["type"] == "token":
                a.cancel()
    assert events[-1]["status"] == "cancelled"
    assert not a.manager.lock.locked()
    assert a.history()[-1]["content"] == "Partial answer"


@pytest.mark.asyncio
async def test_unlimited_provider_has_no_hidden_stream_deadline():
    from fih.runtime import OllamaProvider

    closed = []

    class Response:
        status_code = 200

        async def aiter_lines(self):
            yield '{"message":{"content":"Hello"}}'
            yield '{"done":true}'

    class Context:
        async def __aenter__(self):
            return Response()

        async def __aexit__(self, *args):
            closed.append(True)

    class Client:
        def stream(self, *args, **kwargs):
            assert kwargs["timeout"].read is None
            return Context()

    p = OllamaProvider(stream_timeout=0)
    await p.client.aclose()
    p.client = Client()
    events = [e async for e in p.stream({}, asyncio.Event())]
    assert events[-1]["done"] and closed


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_task_deadlines_are_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="timeout"):
        Agent(Store(tmp_path / "data"), tmp_path, provider=Provider(), timeout=value)
