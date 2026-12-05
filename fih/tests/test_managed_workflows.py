import json
from pathlib import Path
from fih.storage import Store


def test_default_workflow_artifacts_restore_and_replay_in_clean_instance(tmp_path):
    from fih.workflows.managed import run_managed

    source = tmp_path / "integral.json"
    source.write_text(json.dumps({"task": "integral", "expression": "x*exp(x)", "bounds": [0, 2]}))
    store = Store(tmp_path / "original")
    result = run_managed(store, "math", source)
    assert result["results"]["verified"]
    assert store.query("SELECT status FROM jobs WHERE id=?", (result["job_id"],))[0]["status"] == "completed"
    relative = result["managed_artifacts"]["config"]
    assert relative.startswith("managed/experiments/")
    restored = Store.restore(store.backup(tmp_path / "backup.zip"), tmp_path / "restored")
    source.unlink()
    replay = run_managed(restored, "math", restored.managed_path(relative))
    assert replay["results"] == result["results"]
    assert not restored.diagnostics()["missing_files"]


def test_invalid_workflow_is_a_durable_failed_job(tmp_path):
    from fih.workflows.managed import run_managed
    import pytest

    config = tmp_path / "bad.json"
    config.write_text('{"task":"unsupported"}')
    store = Store(tmp_path / "data")
    with pytest.raises(ValueError):
        run_managed(store, "math", config)
    row = store.query("SELECT * FROM jobs")[0]
    assert row["status"] == "failed" and row["error"]
