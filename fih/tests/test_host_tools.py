import asyncio, json, os
from pathlib import Path
import pytest
from fih.storage import Store


def host(tmp_path, access="workspace"):
    from fih.host_tools import HostTools

    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return HostTools(Store(tmp_path / "data"), work, access), work


def test_read_only_cannot_write_or_execute(tmp_path):
    h, w = host(tmp_path, "read")
    with pytest.raises(PermissionError):
        h.write_file("a.txt", "data")

    async def run():
        with pytest.raises(PermissionError):
            await h.execute("printf nope", asyncio.Event())

    asyncio.run(run())
    assert not (w / "a.txt").exists()


def test_file_checkpoint_conflict_and_restore(tmp_path):
    h, w = host(tmp_path)
    (w / "a.txt").write_text("old")
    h.read_file("a.txt")
    result = h.write_file("a.txt", "new")
    assert (w / "a.txt").read_text() == "new"
    (w / "a.txt").write_text("later")
    with pytest.raises(ValueError, match="changed"):
        h.restore(result["checkpoint_id"])
    (w / "a.txt").write_text("new")
    h.restore(result["checkpoint_id"])
    assert (w / "a.txt").read_text() == "old"
    assert h.store.query("SELECT * FROM audit_events")


def test_workspace_rejects_symlink_escape_full_is_explicit(tmp_path):
    h, w = host(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (w / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PermissionError):
        h.write_file("escape/a.txt", "escape")
    full, _ = host(tmp_path, "full")
    full.write_file(str(outside / "ok.txt"), "explicit host write")
    assert (outside / "ok.txt").read_text() == "explicit host write"


def test_workspace_shell_executes_tests_but_cannot_access_host_home(tmp_path):
    h, w = host(tmp_path)
    (w / "sum.py").write_text('assert 7*19==133\nprint("EXECUTED")')

    async def run():
        result = await h.execute("python3 sum.py", asyncio.Event())
        assert result["exit_code"] == 0 and "EXECUTED" in result["stdout"]
        result = await h.execute("test ! -e " + str(Path.home()), asyncio.Event())
        assert result["exit_code"] == 0

    asyncio.run(run())


def test_shell_timeout_cancel_and_output_cap(tmp_path):
    h, w = host(tmp_path, "full")

    async def run():
        r = await h.execute("sleep 10", asyncio.Event(), timeout=0.1)
        assert r["timed_out"]
        cancel = asyncio.Event()
        task = asyncio.create_task(h.execute("sleep 10", cancel))
        await asyncio.sleep(0.1)
        cancel.set()
        r = await task
        assert r["cancelled"]
        r = await h.execute("python3 -c 'print(\"x\"*100000)'", asyncio.Event())
        assert len(r["stdout"]) <= 32768 and r["truncated"]

    asyncio.run(run())


def test_tool_schema_denies_self_escalation_and_records_calls(tmp_path):
    h, w = host(tmp_path)

    async def run():
        with pytest.raises(ValueError):
            await h.dispatch("set_access", {"access": "full"}, asyncio.Event())
        with pytest.raises(ValueError):
            await h.dispatch("write_file", {"path": "x", "content": "y", "access": "full"}, asyncio.Event())
        result = await h.dispatch("write_file", {"path": "x", "content": "y"}, asyncio.Event())
        assert result["checkpoint_id"]

    asyncio.run(run())
    assert h.store.query("SELECT * FROM tool_calls WHERE status='completed'")


def test_concurrent_file_edit_is_not_overwritten(tmp_path):
    h, w = host(tmp_path)
    p = w / "file.txt"
    p.write_text("original")
    h.read_file("file.txt")
    p.write_text("user changed it")
    with pytest.raises(ValueError, match="changed"):
        h.write_file("file.txt", "model change")
    assert p.read_text() == "user changed it"


def test_scoped_read_resists_parent_symlink_swap(tmp_path, monkeypatch):
    h, w = host(tmp_path)
    (w / "folder").mkdir()
    (w / "folder/a").write_text("safe")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a").write_text("outside")
    original = h.path

    def swapped(value):
        p = original(value)
        (w / "folder").rename(w / "old")
        (w / "folder").symlink_to(outside, target_is_directory=True)
        return p

    monkeypatch.setattr(h, "path", swapped)
    with pytest.raises((PermissionError, OSError)):
        h.read_file("folder/a")
