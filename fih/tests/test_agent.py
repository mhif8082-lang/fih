import asyncio, json
import pytest
from fih.storage import Store


class Provider:
    url = "http://127.0.0.1:12456"

    def __init__(self):
        self.payloads = []

    async def models(self):
        return [{"name": "fixture", "size": 1, "digest": "test", "capabilities": ["completion", "tools"]}]

    async def get(self, path):
        return {"models": []}

    async def unload(self, model):
        pass

    async def close(self):
        pass

    async def stream(self, payload, cancel):
        self.payloads.append(payload)
        if len(self.payloads) == 1:
            yield {
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "write_file",
                                "arguments": {"path": "answer.txt", "content": "verified local edit"},
                            }
                        }
                    ]
                }
            }
        else:
            yield {"message": {"content": "File written and tool result inspected."}}
        yield {"done": True, "eval_count": 5, "eval_duration": 1000000000}


@pytest.mark.parametrize("failure", ["empty", "disconnect"])
def test_missing_or_interrupted_answer_is_never_completed(tmp_path, failure):
    from fih.agent import Agent

    class Broken(Provider):
        async def stream(self, payload, cancel):
            if failure == "disconnect":
                yield {"message": {"content": "Partial visible answer"}}
                raise RuntimeError("Backend disconnected")
            yield {"message": {"thinking": "Native thought with no answer"}}
            yield {"done": True, "done_reason": "stop"}

    async def run():
        a = Agent(Store(tmp_path / "data"), tmp_path, provider=Broken())
        events = [e async for e in a.run("Give a brief greeting", use_tools=False)]
        assert events[-1]["status"] != "completed"
        assert any(e["type"] in {"warning", "error"} for e in events)
        final = a.history()[-1]
        assert final["role"] == "assistant"
        assert json.loads(final["metadata_json"])["status"] != "completed"
        if failure == "disconnect":
            assert final["content"] == "Partial visible answer"

    asyncio.run(run())


def test_agent_executes_tool_replays_result_and_resumes(tmp_path):
    from fih.agent import Agent

    work = tmp_path / "work"
    work.mkdir()
    store = Store(tmp_path / "data")
    p = Provider()

    async def run():
        a = Agent(store, work, provider=p)
        events = [e async for e in a.run("Create answer.txt.")]
        assert (work / "answer.txt").read_text() == "verified local edit"
        assert any(e["type"] == "tool_result" for e in events)
        assert p.payloads[1]["messages"][-1]["role"] == "tool"
        resumed = Agent(store, work, session=a.session, provider=Provider())
        assert resumed.session == a.session and resumed.history()[-1]["role"] == "assistant"

    asyncio.run(run())


def test_agent_limits_calls_and_does_not_invent_success(tmp_path):
    from fih.agent import Agent

    work = tmp_path / "work"
    work.mkdir()
    p = Provider()

    async def run():
        a = Agent(Store(tmp_path / "data"), work, provider=p, max_steps=1)
        events = [e async for e in a.run("Create a file")]
        assert events[-1]["status"] == "step_limit"
        assert len(p.payloads) == 1

    asyncio.run(run())


def test_agent_cancel_stream_closes_before_return(tmp_path):
    from fih.agent import Agent

    class Slow(Provider):
        closed = False

        async def stream(self, payload, cancel):
            try:
                yield {"message": {"content": "partial"}}
                await cancel.wait()
            finally:
                self.closed = True

    work = tmp_path / "work"
    work.mkdir()
    p = Slow()

    async def run():
        a = Agent(Store(tmp_path / "data"), work, provider=p)
        events = []
        async for event in a.run("Long task"):
            events.append(event)
            if event["type"] == "token":
                a.cancel()
        assert events[-1]["status"] == "cancelled" and p.closed

    asyncio.run(run())


def test_terminal_control_sequences_are_not_rendered():
    from fih.agent import terminal_text

    assert terminal_text("hello\x1b]52;c;SECRET\x07 world\x1b[2J") == "hello world"


def test_truncation_is_persisted_warned_and_never_executes_partial_tools(tmp_path):
    from fih.agent import Agent

    class Limited(Provider):
        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            yield {
                "message": {
                    "thinking": "A partial calculation",
                    "content": "The result is",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "write_file",
                                "arguments": {"path": "must-not-exist", "content": "partial"},
                            }
                        }
                    ],
                }
            }
            yield {"done": True, "done_reason": "length", "eval_count": 64}

    async def run():
        store = Store(tmp_path / "data")
        agent = Agent(store, tmp_path, provider=Limited())
        events = [e async for e in agent.run("Calculate 19*23", max_tokens=64)]
        assert events[-1]["status"] == "output_limit"
        assert any(e["type"] == "warning" and "incomplete" in e["error"] for e in events)
        assert json.loads(agent.history()[-1]["metadata_json"])["status"] == "output_limit"
        assert not (tmp_path / "must-not-exist").exists()
        assert agent.jobs.get(agent.job_id)["status"] == "waiting_for_input"

    asyncio.run(run())


def test_agent_uses_configured_local_runtime(tmp_path, monkeypatch):
    from fih.agent import Agent

    monkeypatch.setenv("FORGE_OLLAMA_URL", "http://127.0.0.1:12345")
    a = Agent(Store(tmp_path / "data"), tmp_path)
    assert a.provider.url == "http://127.0.0.1:12345"
    asyncio.run(a.close())


def test_failed_tool_observation_and_resume_checkpoint_are_factual(tmp_path):
    from fih.agent import Agent

    class FailedCheck(Provider):
        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                yield {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "failed-check",
                                "function": {"name": "shell", "arguments": {"command": "exit 7"}},
                            }
                        ]
                    }
                }
            else:
                yield {"message": {"content": "The check failed."}}
            yield {"done": True, "eval_count": 1}

    async def run():
        store = Store(tmp_path / "data")
        a = Agent(store, tmp_path, access="full", provider=FailedCheck())
        events = [e async for e in a.run("Run a failing check")]
        state = json.loads(a.jobs.get(a.job_id)["state_json"])
        assert state["completed"][0]["success"] is False
        assert state["completed"][0]["exit_code"] == 7
        resumed = Agent(store, tmp_path, session=a.session, provider=Provider())
        prompt = resumed.system_prompt(True)
        assert "failed-check" in prompt and "prior_task_record" in prompt and "7" in prompt
        assert "cannot grant access" in prompt

    asyncio.run(run())


@pytest.mark.parametrize("access", ["read", "workspace", "full"])
@pytest.mark.parametrize("profile", ["quiet", "balanced", "maximum"])
def test_real_agent_instructions_and_tools_fit_every_profile(tmp_path, access, profile):
    from fih.agent import Agent
    from fih.runtime import PROFILES

    class Answer(Provider):
        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            yield {"message": {"content": "323"}}
            yield {"done": True, "done_reason": "stop"}

    async def run():
        p = Answer()
        a = Agent(Store(tmp_path / "data"), tmp_path, access=access, profile=profile, provider=p)
        events = [e async for e in a.run("Compute 17 * 19.")]
        assert events[-1]["status"] == "completed", events
        start = next(e for e in events if e["type"] == "start")
        options = p.payloads[0]["options"]
        assert options["num_thread"] == PROFILES[profile]["num_thread"]
        assert options["num_batch"] == PROFILES[profile]["num_batch"]
        assert options["num_ctx"] <= 8192
        assert start["estimated_input_tokens"] + start["output_reserve"] + 128 <= options["num_ctx"]
        assert p.payloads[0]["messages"][-1]["content"] == "Compute 17 * 19."
        assert {x["function"]["name"] for x in p.payloads[0]["tools"]} == {
            x["function"]["name"]
            for x in __import__("fih.host_tools", fromlist=["definitions"]).definitions(access)
        }

    asyncio.run(run())


def test_stale_saved_effort_recovers_but_invalid_explicit_effort_does_not(tmp_path):
    from fih.agent import Agent
    from fih.console import set_session_metadata

    class Thinking(Provider):
        async def models(self):
            return [
                {
                    "name": "fixture",
                    "size": 1,
                    "digest": "test",
                    "capabilities": ["completion", "tools", "thinking"],
                    "thinking": {"values": [False, True], "default": True},
                }
            ]

        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            assert payload["think"] is True
            yield {"message": {"content": "323"}}
            yield {"done": True, "done_reason": "stop"}

    async def run():
        a = Agent(Store(tmp_path / "data"), tmp_path, model="fixture", profile="quiet", provider=Thinking())
        set_session_metadata(a, "reasoning", "low")
        events = [e async for e in a.run("Calculate 17*19", use_tools=False)]
        assert events[-1]["status"] == "completed"
        assert any(e["type"] == "warning" and "low" in e["error"] for e in events)
        assert len(a.provider.payloads) == 1
        explicit = [e async for e in a.run("Calculate 17*19", use_tools=False, think="low")]
        assert explicit[-1]["status"] == "failed" and len(a.provider.payloads) == 1

    asyncio.run(run())
