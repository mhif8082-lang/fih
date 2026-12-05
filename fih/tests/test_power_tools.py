"""grep, find_files, multi_edit, web tool gating and per-request seeds."""

import asyncio, json
import pytest
from fih.storage import Store
from fih.host_tools import HostTools, definitions


def tools(tmp_path, access="workspace"):
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "a.py").write_text("def alpha():\n    return 1\n\nclass Beta:\n    pass\n")
    (tmp_path / "src" / "b.txt").write_text("alpha in text\n")
    (tmp_path / "node_modules").mkdir(exist_ok=True)
    (tmp_path / "node_modules" / "x.py").write_text("def alpha(): pass\n")
    return HostTools(Store(tmp_path / ".data"), tmp_path, access)


def run(t, name, args):
    return asyncio.run(t.dispatch(name, args, asyncio.Event()))


def test_grep_regex_glob_and_skips(tmp_path):
    t = tools(tmp_path)
    hits = run(t, "grep", {"pattern": r"^def \w+", "glob": "*.py"})["hits"]
    assert [h["path"] for h in hits] == ["src/a.py"] and hits[0]["line"] == 1
    assert len(run(t, "grep", {"pattern": "ALPHA", "ignore_case": True})["hits"]) == 2
    with pytest.raises(ValueError):
        run(t, "grep", {"pattern": "("})


def test_find_files(tmp_path):
    t = tools(tmp_path)
    assert run(t, "find_files", {"pattern": "*.py"})["files"] == ["src/a.py"]


def test_multi_edit_is_atomic(tmp_path):
    t = tools(tmp_path)
    with pytest.raises(ValueError, match="Edit 2"):
        run(
            t,
            "multi_edit",
            {
                "path": "src/a.py",
                "edits": [{"old": "return 1", "new": "return 2"}, {"old": "missing", "new": "x"}],
            },
        )
    assert "return 1" in (tmp_path / "src" / "a.py").read_text()
    result = run(
        t,
        "multi_edit",
        {
            "path": "src/a.py",
            "edits": [{"old": "return 1", "new": "return 2"}, {"old": "class Beta", "new": "class Gamma"}],
        },
    )
    text = (tmp_path / "src" / "a.py").read_text()
    assert (
        result["edits_applied"] == 2
        and "return 2" in text
        and "class Gamma" in text
        and result["checkpoint_id"]
    )


def test_web_tools_only_with_full_access_and_never_local(tmp_path):
    names = lambda access: {d["function"]["name"] for d in definitions(access)}
    assert (
        "web_fetch" not in names("workspace")
        and "web_fetch" in names("full")
        and "multi_edit" not in names("read")
    )
    with pytest.raises(PermissionError):
        run(tools(tmp_path), "web_fetch", {"url": "https://example.com"})
    with pytest.raises(PermissionError):
        run(tools(tmp_path, "full"), "web_fetch", {"url": "http://127.0.0.1:8787/api/health"})


def test_seed_random_by_default_and_pinnable(tmp_path):
    from fih.agent import Agent
    from fih.console import command

    class P:
        url = "http://127.0.0.1:1"

        async def close(self):
            pass

    agent = Agent(Store(tmp_path / "d"), tmp_path, provider=P())
    seeds = {agent.sampling()["seed"] for _ in range(5)}
    assert len(seeds) > 1
    asyncio.run(command(agent, "/seed 7"))
    assert agent.sampling() == {"seed": 7}
    with pytest.raises(ValueError):
        asyncio.run(command(agent, "/seed abc"))


def test_failed_edit_shows_the_real_line(tmp_path):
    t = tools(tmp_path)
    with pytest.raises(ValueError) as info:
        run(t, "multi_edit", {"path": "src/a.py", "edits": [{"old": "        return 1", "new": "x"}]})
    assert "line 2: '    return 1'" in str(info.value)
    with pytest.raises(ValueError, match="appears inside") as info:
        run(t, "multi_edit", {"path": "src/a.py", "edits": [{"old": "alpha():  ", "new": "x"}]})
    assert "line 1: 'def alpha():'" in str(info.value)
