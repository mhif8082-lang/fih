import pytest
from fih.runtime import budget_messages


def test_tool_call_and_results_are_kept_as_one_group():
    messages = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "Keep current task"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "x"}}}],
        },
        {"role": "tool", "tool_name": "read_file", "content": "x" * 1500},
    ]
    selected, _ = budget_messages(messages, 2048, 256)
    assert selected == messages
    with pytest.raises(ValueError, match="context"):
        budget_messages(messages, 512, 256)


def test_tool_arguments_count_toward_context_budget():
    messages = [
        {"role": "user", "content": "Write"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "write_file", "arguments": {"content": "x" * 10000}}}],
        },
        {"role": "tool", "content": "done"},
    ]
    with pytest.raises(ValueError, match="context"):
        budget_messages(messages, 1024, 256)


def test_serialized_names_ids_and_unicode_are_counted():
    messages = [
        {"role": "user", "content": "Keep the newest question"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "x" * 9000, "function": {"name": "read_file", "arguments": {"path": 'é雪\\"'}}}
            ],
        },
        {"role": "tool", "tool_call_id": "x" * 9000, "name": "read_file", "content": "done"},
    ]
    with pytest.raises(ValueError, match="context"):
        budget_messages(messages, 2048, 256)


def test_large_result_is_valid_json_with_a_verified_artifact(tmp_path):
    import json, hashlib
    from fih.agent import bounded_observation
    from fih.storage import Store

    store = Store(tmp_path)
    raw = {"stdout": '雪\\"' * 12000, "exit_code": 0}
    text, artifact = bounded_observation(store, raw, byte_budget=2000)
    parsed = json.loads(text)
    assert parsed["truncated"] and len(text.encode()) <= 2000
    p = store.managed_path(artifact["path"])
    assert json.loads(p.read_text()) == raw
    assert hashlib.sha256(p.read_bytes()).hexdigest() == artifact["sha256"]


@pytest.mark.parametrize("context", [850, 900, 1100])
def test_compaction_notice_is_budgeted_before_selecting_retained_rounds(context):
    import copy

    messages = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "Preserve current question"},
    ]
    for n in range(4):
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": str(n), "function": {"name": "read_file", "arguments": {"path": str(n)}}}
                    ],
                },
                {"role": "tool", "tool_call_id": str(n), "content": "x" * 100},
            ]
        )
    original = copy.deepcopy(messages)
    selected, info = budget_messages(messages, context, 200, compact_tools=True)
    assert info["compacted_tool_messages"] > 0
    assert info["estimated_input_tokens"] + 200 + 128 <= context
    assert selected[-2:] == messages[-2:] and messages == original
    assert selected[1]["content"].startswith("Preserve current question")
    ids = {c["id"] for m in selected for c in m.get("tool_calls", [])}
    assert all(m["tool_call_id"] in ids for m in selected if m["role"] == "tool")
