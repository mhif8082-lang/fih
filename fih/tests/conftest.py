import pytest


@pytest.fixture
def stable_inference_resources(monkeypatch):
    """Scripted inference never allocates weights or consumes laptop VRAM."""
    from fih import runtime

    monkeypatch.setattr(
        runtime,
        "resources",
        lambda _: {
            "memory": {
                "total_bytes": 16 * 2**30,
                "available_bytes": 12 * 2**30,
                "used_bytes": 4 * 2**30,
            },
            "gpus": [],
            "temperatures": {},
        },
    )
