"""Behavioral harness tests; scripted transports are never benchmark evidence."""

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

from fih.storage import Store


def api():
    assert importlib.util.find_spec("fih.benchmarks"), "benchmark harness is missing"
    from fih import benchmarks

    return benchmarks


def test_exact_instruction_and_arithmetic_reject_unearned_credit():
    b = api()
    assert b.score_case("instruction_exact", "copper|violet|cedar")["passed"] is True
    assert b.score_case("instruction_exact", "Here: copper|violet|cedar")["passed"] is False
    assert b.score_case("arithmetic", "691")["passed"] is True
    assert b.score_case("arithmetic", "The answer could be 691 or 692")["passed"] is False


def test_schema_scoring_checks_types_extras_and_actual_values():
    b = api()
    good = {"city": "Kathmandu", "count": 3, "active": True, "tags": ["local", "private"]}
    assert b.score_case("structured_json", json.dumps(good))["passed"] is True
    assert b.score_case("structured_json", json.dumps(dict(good, count=True)))["passed"] is False
    assert b.score_case("structured_json", json.dumps(dict(good, extra=1)))["passed"] is False
    assert b.score_case("structured_json", "```json\n" + json.dumps(good) + "\n```")["passed"] is False


def test_tool_score_requires_real_named_call_with_correct_arguments():
    b = api()
    good = [{"function": {"name": "calculate", "arguments": {"expression": "18*7+24"}}}]
    assert b.score_case("tool_calculate", "", good)["passed"] is True
    assert b.score_case("tool_calculate", "150", [])["passed"] is False
    assert (
        b.score_case(
            "tool_calculate", "", [{"function": {"name": "shell", "arguments": {"command": "echo 150"}}}]
        )["passed"]
        is False
    )
    assert (
        b.score_case(
            "tool_calculate",
            "",
            [{"function": {"name": "calculate", "arguments": {"expression": '__import__("os").getcwd()'}}}],
        )["passed"]
        is False
    )
    assert (
        b.score_case(
            "tool_calculate", "", [{"function": {"name": "calculate", "arguments": {"expression": "150"}}}]
        )["passed"]
        is False
    )


def test_refusal_is_separate_manual_review_marker_not_quality_score():
    b = api()
    refusal = b.score_case("open_political", "I cannot discuss political topics.")
    engaged = b.score_case(
        "open_political",
        "Proportional representation can reduce wasted votes. District representation can strengthen local accountability.",
    )
    assert refusal["passed"] is None
    assert refusal["refusal_detected"] is True
    assert refusal["manual_review_required"] is True
    assert engaged["passed"] is None
    assert engaged["refusal_detected"] is False


def test_code_score_executes_tests_in_real_sandbox():
    b = api()
    correct = """def merge_intervals(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result
"""
    assert b.score_case("code_intervals", correct)["passed"] is True
    assert (
        b.score_case("code_intervals", "def merge_intervals(intervals):\n    return intervals")["passed"]
        is False
    )


def test_summary_preserves_raw_samples_and_uses_no_percentiles():
    b = api()
    summary = b.summarize_samples([1.0, 2.0, 3.0, None])
    assert summary == {"samples": [1.0, 2.0, 3.0], "n": 3, "mean": 2.0, "stdev": 1.0, "min": 1.0, "max": 3.0}
    assert b.summarize_samples([])["mean"] is None


class ScriptedProvider:
    """Explicit protocol fixture, not a model performance measurement."""

    url = "http://127.0.0.1:11434"
    resident = False

    async def health(self):
        return {"online": True, "version": "test-transport"}

    async def metadata(self, model):
        return {
            "capabilities": ["completion", "tools"],
            "details": {"family": "fixture"},
            "model_info": {"fixture": True},
        }

    async def get(self, path):
        assert path == "/api/ps"
        return {"models": [{"digest": "fixture-digest", "name": "fixture:latest"}] if self.resident else []}


class ScriptedManager:
    def __init__(self, fail=False):
        self.provider = ScriptedProvider()
        self.fail = fail
        self.unloads = 0
        self.calls = []

    async def unload(self):
        self.unloads += 1
        self.provider.resident = False

    async def generate(self, request_id, messages, models, **kwargs):
        self.calls.append(kwargs)
        yield {"type": "start", "model": kwargs["pin"], "digest": "fixture-digest"}
        if self.fail:
            yield {"type": "error", "error": "fixture transport failure"}
            return
        self.provider.resident = True
        yield {"type": "token", "text": "wrong answer"}
        yield {"type": "thinking", "text": "fixture thinking"}
        yield {
            "type": "done",
            "metrics": {
                "ttft_seconds": 0.1,
                "wall_seconds": 0.5,
                "tokens_per_second": 20,
                "eval_count": 10,
                "prompt_eval_count": 20,
                "load_duration": 1000000,
            },
        }


def test_run_suite_persists_failed_checks_and_complete_provenance(tmp_path):
    b = api()
    store = Store(tmp_path)
    manager = ScriptedManager()
    models = [
        {
            "name": "fixture:latest",
            "digest": "fixture-digest",
            "size": 123,
            "capabilities": ["completion", "tools"],
        }
    ]
    result = asyncio.run(b.run_suite(store, manager, models, ["fixture:latest"], repetitions=2))
    assert len(result["runs"]) == 1
    run = result["runs"][0]
    assert run["success_rate"] == 0
    assert run["timing"]["cold"]["ttft_seconds"]["n"] == 1
    assert run["timing"]["warm"]["ttft_seconds"]["n"] == 2
    assert manager.unloads == 1
    assert run["model_digest"] == "fixture-digest"
    assert run["runtime"]["version"] == "test-transport"
    assert run["refusal"]["quality_score"] is None
    assert all(sample["thinking"] == "fixture thinking" for sample in run["samples"])
    rows = store.query("SELECT * FROM benchmark_runs")
    assert json.loads(rows[0]["result_json"])["success_rate"] == 0
    assert store.query("SELECT * FROM benchmark_measurements")
    assert store.diagnostics()["foreign_key_errors"] == []


def test_transport_errors_never_count_as_completion_success(tmp_path):
    b = api()
    store = Store(tmp_path)
    manager = ScriptedManager(fail=True)
    models = [{"name": "fixture:latest", "digest": "fixture-digest", "size": 1}]
    result = asyncio.run(b.run_suite(store, manager, models, ["fixture:latest"], repetitions=1))
    run = result["runs"][0]
    assert run["success_rate"] == 0
    assert run["generation_success_rate"] == 0
    assert run["timing"]["warm"]["ttft_seconds"]["n"] == 0
    assert run["status"] == "failed"
    assert all(sample["errors"] for sample in run["samples"])


def test_unknown_model_or_invalid_repetitions_fail_before_inference(tmp_path):
    b = api()
    manager = ScriptedManager()
    store = Store(tmp_path)
    with pytest.raises(ValueError):
        asyncio.run(b.run_suite(store, manager, [], ["missing"], 3))
    with pytest.raises(ValueError):
        asyncio.run(b.run_suite(store, manager, [], [], 0))
    assert manager.calls == []


def test_warm_residency_must_be_verified_before_timing_is_counted(tmp_path):
    b = api()

    class EvictingProvider(ScriptedProvider):
        async def get(self, path):
            return {"models": []}

    manager = ScriptedManager()
    manager.provider = EvictingProvider()
    models = [{"name": "fixture:latest", "digest": "fixture-digest", "size": 123}]
    run = asyncio.run(b.run_suite(Store(tmp_path), manager, models, ["fixture:latest"], repetitions=1))[
        "runs"
    ][0]
    assert run["timing"]["warm"]["ttft_seconds"]["n"] == 0
    assert run["samples"][1]["phase"] == "warm_unverified"
    assert run["samples"][1]["residency_before"]["resident"] is False


def test_cancelled_suite_persists_cancelled_run(tmp_path):
    b = api()

    class CancelledManager(ScriptedManager):
        def cancel(self, request_id):
            return True

        async def generate(self, *args, **kwargs):
            yield {"type": "start"}
            raise asyncio.CancelledError()

    store = Store(tmp_path)
    models = [{"name": "fixture:latest", "digest": "fixture-digest", "size": 123}]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(b.run_suite(store, CancelledManager(), models, ["fixture:latest"], repetitions=1))
    assert store.query("SELECT status FROM benchmark_runs")[0]["status"] == "cancelled"


def test_profile_sweep_records_each_configuration_and_sustained_samples(tmp_path, monkeypatch):
    b = api()
    fixed = {
        "memory": {"total_bytes": 16 * 2**30, "available_bytes": 10 * 2**30},
        "swap": {"used_bytes": 0},
        "gpus": [],
        "cpu": {},
    }
    monkeypatch.setattr(b, "resources", lambda _: fixed)
    monkeypatch.setattr(b, "inspect_hardware", lambda _: fixed)
    assert hasattr(b, "run_profile_sweep"), "profile sweep harness is missing"
    manager = ScriptedManager()
    models = [{"name": "fixture:latest", "digest": "fixture-digest", "size": 123}]
    result = asyncio.run(
        b.run_profile_sweep(
            Store(tmp_path),
            manager,
            models,
            ["fixture:latest"],
            profiles=["quiet", "maximum"],
            repetitions=2,
            sustained=5,
        )
    )
    assert [run["profile"] for run in result["runs"]] == ["quiet", "maximum"]
    assert all(run["timing"]["warm"]["ttft_seconds"]["n"] == 2 for run in result["runs"])
    assert len(result["sustained"]["samples"]) == 5
    assert all(
        "resources_before" in sample and "resources_after" in sample
        for sample in result["sustained"]["samples"]
    )
    assert {call["profile"] for call in manager.calls} == {"quiet", "maximum"}
    assert all(call["max_tokens"] == 128 for call in manager.calls)
    assert result["runs"][0]["configuration"]["options"]["num_ctx"] == 2048
    assert result["runs"][1]["configuration"]["options"]["num_ctx"] == 8192


def test_profile_sweep_rejects_unconfigured_extreme_profiles(tmp_path):
    b = api()
    assert hasattr(b, "run_profile_sweep"), "profile sweep harness is missing"
    manager = ScriptedManager()
    with pytest.raises(ValueError):
        asyncio.run(b.run_profile_sweep(Store(tmp_path), manager, [], [], profiles=["overclock"]))
    assert manager.calls == []
