from fastapi.testclient import TestClient
import pytest
import json


def test_persistence_survives_app_restart(tmp_path):
    from fih.app import create_app

    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        created = client.post("/api/conversations", json={"title": "Persistent local chat"}).json()
        assert created["id"] > 0
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        assert (
            client.get(f'/api/conversations/{created["id"]}').json()["conversation"]["title"]
            == "Persistent local chat"
        )
        assert client.delete(f'/api/conversations/{created["id"]}').status_code == 200


def test_external_origin_cannot_change_settings(tmp_path):
    from fih.app import create_app

    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        assert (
            client.post(
                "/api/settings", json={"style": "creative"}, headers={"Origin": "https://evil.example"}
            ).status_code
            == 403
        )
        assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
        assert client.post("/api/settings", json={"profile": "maximum"}).status_code == 200
        assert client.post("/api/settings", json={"profile": "overclock"}).status_code == 422


def test_import_search_and_citation_roundtrip(tmp_path):
    from fih.app import create_app

    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/knowledge/import",
            files={"files": ("orbit.md", b"The calibrated orbital period is 37 days.", "text/plain")},
        )
        assert response.status_code == 200, response.text
        results = client.get("/api/knowledge/search", params={"q": "orbital period"}).json()["results"]
        assert "37 days" in results[0]["text"]
        assert client.get(f'/api/knowledge/chunks/{results[0]["id"]}').json()["text"] == results[0]["text"]


def test_empty_web_response_is_visible_and_persisted_as_incomplete(tmp_path):
    from fih.app import create_app

    class Provider:
        url = "http://127.0.0.1:12462"

        async def health(self):
            return {"online": True, "version": "fixture"}

        async def models(self):
            return [{"name": "fixture", "digest": "empty", "size": 1, "capabilities": ["completion"]}]

        async def get(self, path):
            return {"models": []}

        async def unload(self, name):
            pass

        async def close(self):
            pass

        async def stream(self, payload, cancel):
            yield {"done": True, "done_reason": "stop"}

    app = create_app(tmp_path, provider=Provider())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post("/api/chat", json={"message": "Give a greeting"})
        events = [json.loads(line) for line in response.text.splitlines()]
        assert any(e["type"] == "warning" and "no answer" in e["error"] for e in events)
        assert events[-1]["status"] == "empty_response"
        assert (
            app.state.store.query("SELECT status FROM jobs WHERE kind='chat'")[0]["status"]
            == "waiting_for_input"
        )
        assert (
            json.loads(
                app.state.store.query("SELECT metadata_json FROM messages WHERE role='assistant'")[0][
                    "metadata_json"
                ]
            )["status"]
            == "empty_response"
        )


@pytest.mark.parametrize("allowed", [False, True])
def test_model_tool_proposal_cannot_grant_request_permission(tmp_path, allowed):
    from fih.app import create_app

    class Provider:
        url = "http://127.0.0.1:12455"

        async def health(self):
            return {"online": True, "version": "test"}

        async def models(self):
            return [
                {
                    "name": "fixture",
                    "digest": "test",
                    "size": 1,
                    "capabilities": ["completion", "tools"],
                    "details": {"family": "fixture"},
                }
            ]

        async def get(self, path):
            return {"models": []}

        async def unload(self, model):
            pass

        async def close(self):
            pass

        async def stream(self, payload, cancel):
            yield {
                "message": {
                    "tool_calls": [{"function": {"name": "calculate", "arguments": {"expression": "19*7"}}}]
                }
            }
            yield {"done": True}

    app = create_app(tmp_path, provider=Provider())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        response = client.post(
            "/api/chat",
            json={"message": "A model may propose a tool regardless of permission.", "tools": allowed},
        )
        assert response.status_code == 200
        assert len(app.state.store.query("SELECT * FROM tool_calls")) == int(allowed)
        assert len(app.state.store.query("SELECT * FROM permission_grants")) == int(allowed)
        assert ("Verified calculation: 133" in response.text) == allowed
        message = app.state.store.query("SELECT metadata_json FROM messages WHERE role='assistant'")[0]
        assert json.loads(message["metadata_json"])["status"] == ("completed" if allowed else "failed")


def test_reasoning_token_limit_is_visible_and_partial_tools_do_not_execute(tmp_path):
    from fih.app import create_app

    class Provider:
        url = "http://127.0.0.1:12461"

        async def health(self):
            return {"online": True, "version": "test"}

        async def models(self):
            return [
                {
                    "name": "fixture",
                    "digest": "test",
                    "size": 1,
                    "capabilities": ["completion", "tools", "thinking"],
                    "thinking": {"values": [False, True], "default": True},
                }
            ]

        async def get(self, path):
            return {"models": []}

        async def unload(self, model):
            pass

        async def close(self):
            pass

        async def stream(self, payload, cancel):
            assert payload["think"] is True
            yield {
                "message": {
                    "thinking": "Observed native output",
                    "tool_calls": [{"function": {"name": "calculate", "arguments": {"expression": "19*7"}}}],
                }
            }
            yield {"done": True, "done_reason": "length"}

    app = create_app(tmp_path, Provider())
    with TestClient(app, base_url="http://127.0.0.1") as client:
        r = client.post("/api/chat", json={"message": "Task", "tools": True, "think": "auto"})
        events = [json.loads(line) for line in r.text.splitlines()]
        assert events[-1]["status"] == "output_limit"
        assert not app.state.store.query("SELECT * FROM tool_calls")
        assert app.state.store.query("SELECT status FROM jobs")[0]["status"] == "waiting_for_input"
        assert (
            json.loads(
                app.state.store.query("SELECT metadata_json FROM messages WHERE role='assistant'")[0][
                    "metadata_json"
                ]
            )["thinking"]
            == "Observed native output"
        )
