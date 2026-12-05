import asyncio
from fastapi.testclient import TestClient


def test_style_edits_persist_and_are_bounded(tmp_path):
    from fih.app import create_app

    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        r = client.post("/api/settings", json={"styles": {"direct": "Give terse answers in plain language."}})
        assert r.status_code == 200, r.text
        assert client.post("/api/settings", json={"styles": {"unknown": "text"}}).status_code == 422
        assert client.post("/api/settings", json={"styles": {"direct": "x" * 4001}}).status_code == 422
        assert (
            client.post(
                "/api/settings", json={"templates": {"Review code": "Review this code and suggest tests:\n"}}
            ).status_code
            == 200
        )
        assert client.post("/api/settings", json={"templates": {"": "empty name"}}).status_code == 422
        assert (
            client.post(
                "/api/settings", json={"templates": {str(i): "prompt" for i in range(26)}}
            ).status_code
            == 422
        )
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1") as client:
        assert (
            client.get("/api/state").json()["settings"]["styles"]["direct"]
            == "Give terse answers in plain language."
        )
        assert (
            client.get("/api/state")
            .json()["settings"]["templates"]["Review code"]
            .startswith("Review this code")
        )


def test_generation_sampling_is_explicit_and_bounded(tmp_path):
    from fih.runtime import InferenceManager

    class Provider:
        url = "http://127.0.0.1:12451"
        options = None

        async def get(self, path):
            return {"models": []}

        async def unload(self, model):
            pass

        async def stream(self, payload, cancel):
            self.options = payload["options"]
            yield {"done": True}

    p = Provider()
    m = InferenceManager(p, tmp_path)

    async def run():
        return [
            e
            async for e in m.generate(
                "custom",
                [{"role": "user", "content": "test"}],
                [{"name": "fixture", "size": 1, "digest": "x", "capabilities": ["completion"]}],
                sampling={"temperature": 0.8, "top_p": 0.95, "seed": 17},
            )
        ]

    asyncio.run(run())
    assert p.options["temperature"] == 0.8 and p.options["seed"] == 17 and p.options["top_p"] == 0.95
