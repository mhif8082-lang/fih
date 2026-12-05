"""Digest-bound model guidance shared across every interface; no brand-based scores."""

import json
from pathlib import Path

USES = {
    "gemma4-e4b-it-qat": "Default for chat, agents, code and images: best local benchmark score (6/7) at Qwen-4B speed, fits 6 GB GPUs.",
    "qwen35-4b": "Fast everyday chat fallback; strong at tool calls.",
    "qwen35-9b": "General reasoning alternative when more latency is acceptable.",
    "gemma4-12b": "Larger reasoning alternative; needs about 9 GB free RAM, so it often cannot load beside other apps.",
    "qwen25-coder-7b": "Direct code generation and repair. Verify code with tests; native tool correctness is weaker than code-only performance.",
    "granite42-8b": "Careful tool use and structured JSON; slower (about 13 tokens/s).",
    "granite41-8b": "Independent text/tool comparison; not the measured default.",
    "gpt-oss-20b": "Opt-in short reasoning/tools; high memory and paging cost on this laptop.",
    "gpt-oss-20b-q4": "Opt-in Harmony reasoning with lower weight storage; long agent tasks have produced malformed tool arguments.",
    "nomic-embed-text": "Document/query embeddings only; cannot answer chat requests.",
}


def describe(model):
    from .runtime import AUTO_CONTEXT_LIMIT

    catalog = json.loads(Path(__file__).with_name("model_catalog.json").read_text())
    entry = next(
        (
            e
            for e in catalog["models"]
            if any(v.get("digest") == model.get("digest") for v in e.get("installed_variants", []))
        ),
        {},
    )
    evaluation = entry.get("local_evaluation", {})
    if evaluation.get("measured_artifact_digest") and evaluation["measured_artifact_digest"] != model.get(
        "digest"
    ):
        evaluation = {}
    caps = model.get("capabilities", [])
    role = USES.get(
        entry.get("id"),
        entry.get("recommendation", {}).get(
            "role",
            "Untested artifact: inspect advertised capabilities and benchmark before selecting it as a default.",
        ),
    )
    if "embedding" in caps and "completion" not in caps:
        role = "Embedding vectors only; not a conversational model."
    security = json.loads(Path(__file__).with_name("security_evaluation.json").read_text()).get(
        model.get("digest"), {}
    )
    return {
        "catalog_id": entry.get("id"),
        "suggested_use": role,
        "runtime_advertised_capabilities": caps,
        "native_context_limit": model.get("details", {}).get("context_length"),
        "practical_context_ceiling": min(
            AUTO_CONTEXT_LIMIT, model.get("details", {}).get("context_length") or 8192
        ),
        "context_note": "Auto grows from the profile base up to 32K before compacting completed history. Explicit --context or /context values are checked against native limits and live memory; advertised capacity is not a local performance measurement.",
        "evaluation_status": (
            "limited local evaluation"
            if evaluation.get("performed_on_target_laptop")
            else "untested artifact"
        ),
        "local_evaluation": evaluation,
        "security_evaluation": security,
        "source": entry.get("upstream", {}),
        "artifact": entry.get("quantized_artifact", {}),
        "limits": entry.get("limitations", []),
        "protocol": model.get("native_protocol", "unknown"),
        "shared_knowledge": "Same local retrieval library and citation validation for every completion model; no weight change.",
        "quality_note": "Small task suites do not establish general intelligence, complete domain coverage or universal tool reliability. Runtime capability flags are not quality scores.",
    }
