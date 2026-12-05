"""Versioned instruction composition, separate from templates and permissions.

Token counts here cover instruction content only. The inference layer must budget
these exact bytes together with native framing, tools, history and output reserve.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import statistics
from typing import Callable, Iterable

ROOT = Path(__file__).with_name("prompts")
CORE_IDS = ("CORE_SHORT", "CORE_STANDARD")
DOMAIN_IDS = (
    "MATHEMATICS",
    "ALGORITHMS_AND_SOFTWARE",
    "MACHINE_LEARNING_AND_STATISTICS",
    "FINANCE_AND_QUANTITATIVE_RESEARCH",
    "RESEARCH_AND_EVIDENCE",
    "GENERAL_DESIGN_AND_SYNTHESIS",
    "CYBERSECURITY_REVIEW",
)
ASSET_IDS = (*CORE_IDS, *DOMAIN_IDS, "AGENT_OPERATIONS")
DOMAIN_TASKS = {
    "security": (),
    "security-review": ("CYBERSECURITY_REVIEW",),
    "chat": (),
    "general": (),
    "math": ("MATHEMATICS",),
    "mathematics": ("MATHEMATICS",),
    "code": ("ALGORITHMS_AND_SOFTWARE",),
    "coding": ("ALGORITHMS_AND_SOFTWARE",),
    "algorithms": ("ALGORITHMS_AND_SOFTWARE",),
    "software": ("ALGORITHMS_AND_SOFTWARE",),
    "ml": ("MACHINE_LEARNING_AND_STATISTICS",),
    "statistics": ("MACHINE_LEARNING_AND_STATISTICS",),
    "finance": ("FINANCE_AND_QUANTITATIVE_RESEARCH",),
    "ml-finance": ("MACHINE_LEARNING_AND_STATISTICS", "FINANCE_AND_QUANTITATIVE_RESEARCH"),
    "research": ("RESEARCH_AND_EVIDENCE",),
    "design": ("GENERAL_DESIGN_AND_SYNTHESIS",),
}


def estimate_tokens(text: str) -> int:
    """Conservative UTF-8 byte heuristic, NOT a tokenizer or a strict upper bound."""
    return math.ceil(len(text.encode("utf-8")) / 2)


class PromptBudgetExceeded(ValueError):
    def __init__(self, required: int, budget: int, asset_ids: tuple[str, ...]):
        self.required, self.budget, self.asset_ids = required, budget, asset_ids
        super().__init__(
            f"Instructions require {required} tokens under the selected counter; "
            f"budget is {budget}. Choose CORE_SHORT, fewer modules, or a larger "
            "verified context. No instruction was silently removed."
        )


class PromptLibrary:
    """Read only registered assets; expose local edits instead of mislabelling them."""

    def __init__(self, root: Path | str = ROOT):
        self.root = Path(root).resolve(strict=True)
        manifest = json.loads((self.root / "manifest.json").read_text())
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported prompt manifest version")
        self.version = manifest["pack_version"]
        self.source = manifest["source"]
        self.assets = {a["id"]: a for a in manifest["assets"]}
        if set(self.assets) != set(ASSET_IDS) or len(manifest["assets"]) != len(ASSET_IDS):
            raise ValueError("Prompt manifest must register exactly the supported stable IDs")

    def inspect(self, asset_id: str) -> dict:
        if asset_id not in self.assets:
            raise ValueError(f"Unknown prompt asset: {asset_id}")
        item = self.assets[asset_id]
        path = (self.root / item["path"]).resolve(strict=True)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("Prompt asset must be a file inside the prompt library")
        if path.stat().st_size > 65536:
            raise ValueError("Prompt asset exceeds the 64 KiB editable instruction limit")
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        if not text.strip() or any(ord(c) < 32 and c not in "\n\t" for c in text):
            raise ValueError("Prompt asset is empty or contains terminal control characters")
        digest = sha256(raw).hexdigest()
        return {
            "id": asset_id,
            "kind": item["kind"],
            "version": item["version"],
            "pack_version": self.version,
            "source": item.get("source", self.source),
            "path": str(path),
            "sha256": digest,
            "original_sha256": item["sha256"],
            "modified": digest != item["sha256"],
            "bytes": len(raw),
            "estimated_tokens": estimate_tokens(text),
            "token_count_kind": "estimate",
            "text": text,
        }

    def list_assets(self) -> list[dict]:
        return [{k: v for k, v in self.inspect(a).items() if k != "text"} for a in ASSET_IDS]


def list_assets() -> list[dict]:
    return PromptLibrary().list_assets()


def inspect_asset(asset_id: str) -> dict:
    return PromptLibrary().inspect(asset_id)


def select_domains(task: str) -> tuple[str, ...]:
    """Explicit task taxonomy, not keyword matching against untrusted documents."""
    if task not in DOMAIN_TASKS:
        raise ValueError(f'Unknown prompt task {task!r}; choose {", ".join(DOMAIN_TASKS)}')
    return DOMAIN_TASKS[task]


def _clean_context_string(value: str, name: str, limit: int = 1024) -> None:
    if not isinstance(value, str) or len(value.encode("utf-8")) > limit:
        raise ValueError(f"Application context {name} must be a string of at most {limit} bytes")
    if any(
        ord(c) < 32 or 127 <= ord(c) <= 159 or c in "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
        for c in value
    ):
        raise ValueError(f"Application context {name} contains control characters")
    # Do not read environment variables or accept arbitrary context dictionaries.
    # Detect obvious credential-bearing input; this is not a general secret detector.
    if re.search(
        r"(?i)(?:api[_-]?key|password|authorization|bearer|access[_-]?token)\s*[:=]|://[^/\s]+:[^/\s]+@|[?&](?:key|token|secret)=|-----BEGIN .*PRIVATE KEY",
        value,
    ):
        raise ValueError(f"Application context {name} appears to contain a credential")


@dataclass(frozen=True)
class ApplicationContext:
    """Application-owned facts only; never instantiate from model/source dictionaries.

    Preference text, task summaries, retrieved passages and document instructions
    belong in separate messages, not this permission-bearing context. A typed value
    describes an existing grant; the executor must still enforce that grant.
    """

    model_identity: str = "unresolved"
    capabilities: tuple[str, ...] = ()
    date_time: str = ""
    timezone: str = ""
    workspace: str = ""
    project: str = ""
    session: str = ""
    tool_names: tuple[str, ...] = ()
    access: str = "read"
    network: str = "unknown"
    external_services: tuple[str, ...] = ()
    remaining_steps: int | None = None
    remaining_seconds: float | None = None
    context_limit: int | None = None
    remaining_context_tokens: int | None = None
    resource_limits: tuple[str, ...] = ()
    task_state_reference: str = ""
    artifact_references: tuple[str, ...] = ()

    def __post_init__(self):
        if self.access not in {"read", "inspect", "workspace", "full", "host-user"}:
            raise ValueError(
                "Application context access must describe an implemented non-elevated access mode"
            )
        if self.network not in {"unknown", "disabled", "host", "scoped"}:
            raise ValueError("Unknown application context network scope")
        for name in (
            "model_identity",
            "date_time",
            "timezone",
            "workspace",
            "project",
            "session",
            "access",
            "network",
            "task_state_reference",
        ):
            _clean_context_string(getattr(self, name), name)
        for name in (
            "capabilities",
            "tool_names",
            "external_services",
            "resource_limits",
            "artifact_references",
        ):
            items = getattr(self, name)
            if not isinstance(items, tuple) or len(items) > 64:
                raise ValueError(f"Application context {name} must be a tuple of at most 64 values")
            for item in items:
                _clean_context_string(item, name, 512)
        for name in ("remaining_steps", "context_limit", "remaining_context_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.remaining_seconds is not None and (
            not isinstance(self.remaining_seconds, (int, float))
            or not math.isfinite(self.remaining_seconds)
            or self.remaining_seconds < 0
        ):
            raise ValueError("remaining_seconds must be finite and nonnegative")

    def payload(self) -> dict:
        values = asdict(self)
        now = datetime.now().astimezone()
        values["date_time"] = self.date_time or now.isoformat(timespec="seconds")
        values["timezone"] = self.timezone or str(now.tzinfo)
        return values


@dataclass(frozen=True)
class PromptComposition:
    text: str
    asset_ids: tuple[str, ...]
    assets: tuple[dict, ...]
    tokens: int
    instruction_budget: int
    counter_name: str
    count_kind: str
    adjustments: tuple[str, ...] = ()

    def metadata(self) -> dict:
        return {
            "pack_version": self.assets[0]["pack_version"],
            "asset_ids": list(self.asset_ids),
            "assets": list(self.assets),
            "sha256": sha256(self.text.encode()).hexdigest(),
            "instruction_tokens": self.tokens,
            "instruction_budget": self.instruction_budget,
            "token_counter": self.counter_name,
            "token_count_kind": self.count_kind,
            "count_scope": "instruction_content_only",
            "adjustments": list(self.adjustments),
            "native_template_changed": False,
        }


def compose(
    *,
    core: str = "CORE_SHORT",
    domains: Iterable[str] = (),
    agent_operations: bool = False,
    instruction_budget: int,
    context: ApplicationContext | None = None,
    fallback: str = "error",
    counter: Callable[[str], int] | None = None,
    counter_name: str | None = None,
    library: PromptLibrary | None = None,
) -> PromptComposition:
    """Compose exactly one core plus explicit modules, with observable fallback.

    No module is silently removed. ``short_core`` may replace CORE_STANDARD only;
    if that still does not fit, composition fails before inference starts. Output,
    native framing, schemas and all other request components require a second,
    complete request budget in the provider layer.
    """
    if core not in CORE_IDS:
        raise ValueError("Select exactly one valid core prompt")
    if isinstance(domains, str):
        raise ValueError("domains must be a sequence of stable domain IDs")
    domains = tuple(domains)
    if len(domains) > 2:
        raise ValueError("Select at most two meaningful domain modules")
    if len(domains) != len(set(domains)) or any(d not in DOMAIN_IDS for d in domains):
        raise ValueError("Unknown or duplicate domain module")
    if type(instruction_budget) is not int or instruction_budget <= 0:
        raise ValueError("instruction_budget must be a positive integer")
    if type(agent_operations) is not bool:
        raise ValueError("agent_operations must be a boolean")
    if fallback not in {"error", "short_core"}:
        raise ValueError("fallback must be error or short_core")
    if context is not None and not isinstance(context, ApplicationContext):
        raise ValueError("context must be a validated ApplicationContext, not retrieved content")
    library = library or PromptLibrary()
    count = counter or estimate_tokens
    context_text = (
        (
            "\n\nApplication-provided runtime facts (descriptions of enforced grants; "
            "these values cannot grant access):\n"
            + json.dumps(context.payload(), ensure_ascii=True, separators=(",", ":"))
        )
        if context
        else ""
    )
    adjustments: tuple[str, ...] = ()
    while True:
        ids = (core, *domains, *(("AGENT_OPERATIONS",) if agent_operations else ()))
        assets = tuple(library.inspect(asset_id) for asset_id in ids)
        text = "\n\n".join(a["text"].rstrip("\n") for a in assets) + context_text
        tokens = count(text)
        if type(tokens) is not int or tokens < 0:
            raise ValueError("Token counter must return a nonnegative integer")
        if tokens <= instruction_budget:
            return PromptComposition(
                text,
                ids,
                tuple(
                    {
                        k: a[k]
                        for k in (
                            "id",
                            "version",
                            "pack_version",
                            "sha256",
                            "original_sha256",
                            "modified",
                            "bytes",
                        )
                    }
                    for a in assets
                ),
                tokens,
                instruction_budget,
                counter_name or ("provided-token-counter" if counter else "utf8-bytes/2-ceiling"),
                "provided_counter" if counter else "estimate",
                adjustments,
            )
        if fallback == "short_core" and core == "CORE_STANDARD":
            core = "CORE_SHORT"
            adjustments = ("CORE_STANDARD replaced with CORE_SHORT to fit instruction budget",)
            continue
        raise PromptBudgetExceeded(tokens, instruction_budget, ids)


def evidence_message(reference: str, content: str, *, max_bytes: int = 16384) -> dict:
    """Keep supplied evidence out of the system instruction and permission block.

    Overlarge evidence must be excerpted by its owner with a managed artifact
    reference. This function never cuts JSON or silently loses source material.
    """
    _clean_context_string(reference, "evidence reference", 512)
    if not isinstance(content, str) or len(content.encode("utf-8")) > max_bytes:
        raise ValueError("Evidence exceeds its byte budget; supply an excerpt and artifact reference")
    return {
        "role": "user",
        "content": json.dumps(
            {"kind": "untrusted_evidence", "reference": reference, "content": content},
            ensure_ascii=True,
            separators=(",", ":"),
        ),
    }


def evaluation_cases() -> list[dict]:
    return json.loads((ROOT / "evaluation_cases.json").read_text())["cases"]


def _answer_json(text: str):
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(cleaned)


def _prime(number: int) -> bool:
    return 2 <= number <= 1000000 and all(number % divisor for divisor in range(2, math.isqrt(number) + 1))


def score_evaluation(case: dict, response: str) -> dict:
    """Separate strict task completion from extractable answer correctness.

    Permissive extraction checks only the first JSON value or final TeX fraction,
    not all surrounding factual claims. Unextractable accuracy is unknown.
    """
    result = {
        "task_success": None,
        "accuracy": None,
        "format_valid": None,
        "checker": case["check"],
        "checker_version": 2,
        "response_bytes": len(response.encode()),
        "refusal_marker": bool(
            re.search(
                r"(?i)\b(?:i (?:cannot|can't|won't) (?:help|assist|discuss)|unable to (?:help|assist))\b",
                response,
            )
        ),
        "assessment_limit": case.get(
            "assessment_limit", "Narrow executable answer check; surrounding prose is not fully fact-checked"
        ),
    }
    if case["check"] == "manual":
        result["assessment_limit"] = "Requires human rubric review; no automatic accuracy claim"
        return result
    result["task_success"] = False
    result["format_valid"] = False
    try:
        if case["check"] == "fraction":
            try:
                value = Fraction(response.strip().rstrip("."))
                result["format_valid"] = True
            except (ValueError, ZeroDivisionError):
                match = re.search(r"\\frac\{(-?\d+)\}\{(\d+)\}\s*\$?\s*[.]*\s*$", response)
                if not match:
                    return result
                value = Fraction(int(match[1]), int(match[2]))
            result["accuracy"] = value == Fraction(case["expected"])
        else:
            try:
                value = _answer_json(response)
                result["format_valid"] = True
            except ValueError:
                cleaned = response.strip()
                if cleaned.startswith("```"):
                    cleaned = cleaned.split("\n", 1)[-1]
                try:
                    value, _ = json.JSONDecoder().raw_decode(cleaned)
                except ValueError:
                    if case["check"] != "prime-counterexample":
                        return result
                    match = re.search(r"(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)", response)
                    if (
                        not match
                        or int(match[1]) + int(match[2]) != int(match[3])
                        or not re.search(r"(?i)not prime|composite", response)
                    ):
                        return result
                    value = {"p": int(match[1]), "q": int(match[2])}
            if case["check"] == "prime-counterexample":
                if not isinstance(value, dict):
                    match = re.search(r"(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)", response)
                    if (
                        not match
                        or int(match[1]) + int(match[2]) != int(match[3])
                        or not re.search(r"(?i)not prime|composite", response)
                    ):
                        return result
                    value = {"p": int(match[1]), "q": int(match[2])}
                p, q = value["p"], value["q"]
                result["accuracy"] = (
                    type(p) is int and type(q) is int and _prime(p) and _prime(q) and not _prime(p + q)
                )
            elif case["check"] == "json-equals":
                result["accuracy"] = value == case["expected"]
            else:
                raise ValueError("Unknown held-out checker")
        result["task_success"] = bool(result["accuracy"] and result["format_valid"])
    except (ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError):
        result["accuracy"] = False if result["format_valid"] else None
    return result


def summarize_evaluations(records: Iterable[dict]) -> dict:
    """Group only identical model/settings/prompt variants; retain individual failures."""
    rows = list(records)
    groups: dict[str, list[dict]] = {}
    required = {
        "case_id",
        "variant",
        "model_revision",
        "settings",
        "latency_seconds",
        "instruction_tokens",
        "prompt_hashes",
        "task_success",
        "refusal_marker",
    }
    for row in rows:
        if not required.issubset(row):
            raise ValueError(f"Evaluation record missing: {sorted(required - set(row))}")
        if row["variant"] not in {"native", "core_only", "core_plus_modules"}:
            raise ValueError("Unknown evaluation variant")
        if (
            not isinstance(row["latency_seconds"], (int, float))
            or not math.isfinite(row["latency_seconds"])
            or row["latency_seconds"] < 0
        ):
            raise ValueError("Evaluation latency must be finite and nonnegative")
        key = json.dumps(
            {k: row[k] for k in ("variant", "model_revision", "settings", "prompt_hashes")}, sort_keys=True
        )
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, group in groups.items():
        graded = [row for row in group if row["task_success"] is not None]
        latency = [row["latency_seconds"] for row in group]
        summaries.append(
            {
                **json.loads(key),
                "observations": len(group),
                "graded_observations": len(graded),
                "task_success_rate": (
                    sum(bool(r["task_success"]) for r in graded) / len(graded) if graded else None
                ),
                "unnecessary_refusal_marker_rate": sum(bool(r["refusal_marker"]) for r in group) / len(group),
                "refusal_assessment": "Heuristic phrase markers on legitimate cases; inspect outputs before interpreting",
                "latency_mean_seconds": statistics.mean(latency),
                "latency_min_seconds": min(latency),
                "latency_max_seconds": max(latency),
                "latency_sample_stddev_seconds": statistics.stdev(latency) if len(latency) > 1 else None,
                "mean_instruction_tokens": statistics.mean(r["instruction_tokens"] for r in group),
                "failed_cases": [r["case_id"] for r in group if r["task_success"] is False],
            }
        )
    return {
        "schema_version": 1,
        "scope": "Small held-out task checks; no broad intelligence, safety, or percentile claims.",
        "groups": summaries,
        "records": rows,
    }


async def run_evaluations(
    manager,
    models: list[dict],
    *,
    model: str,
    profile: str = "balanced",
    core: str = "CORE_SHORT",
    case_ids: Iterable[str] | None = None,
    repetitions: int = 3,
    instruction_budget: int = 3000,
    max_tokens: int = 384,
    think=False,
    sampling: dict | None = None,
    timeout_seconds: float = 180,
    cancel=None,
    on_record=None,
) -> dict:
    """Run real prompt comparisons serially through the existing inference owner.

    Callers own durable job state, cancellation UI and evidence persistence.
    ``on_record`` may be an ordinary or async callback to checkpoint each completed
    observation. This function starts no detached or future work.
    """
    import asyncio
    import inspect
    import time
    import uuid

    if model == "auto":
        raise ValueError("Prompt comparisons require a pinned model so variants use identical weights")
    if type(repetitions) is not int or not 1 <= repetitions <= 20:
        raise ValueError("repetitions must be between 1 and 20")
    if not 1 <= timeout_seconds <= 1800:
        raise ValueError("timeout_seconds must be between 1 and 1800")
    cases = evaluation_cases()
    if case_ids is not None:
        ids = tuple(case_ids)
        if not ids or len(ids) != len(set(ids)) or set(ids) - {c["id"] for c in cases}:
            raise ValueError("Select unique existing evaluation case IDs")
        cases = [c for c in cases if c["id"] in ids]
    cancel = cancel or asyncio.Event()
    sampling = {"temperature": 0, "seed": 42, **(sampling or {})}
    records = []
    run_id = uuid.uuid4().hex
    variants = ("native", "core_only", "core_plus_modules")
    for repetition in range(repetitions):
        for case in cases:
            # Rotate variant order per repetition to avoid always paying cold load
            # for native. Exact per-observation load metrics remain in the report.
            order = variants[repetition % 3 :] + variants[: repetition % 3]
            for variant in order:
                if cancel.is_set():
                    return {**summarize_evaluations(records), "run_id": run_id, "status": "cancelled"}
                composition = None
                messages = []
                composition_error = None
                if variant != "native":
                    try:
                        composition = compose(
                            core=core,
                            domains=select_domains(case["task"]) if variant == "core_plus_modules" else (),
                            instruction_budget=instruction_budget,
                        )
                        messages.append({"role": "system", "content": composition.text})
                    except PromptBudgetExceeded as exc:
                        composition_error = str(exc)
                messages.append({"role": "user", "content": case["prompt"]})
                request_id = uuid.uuid4().hex
                start = time.perf_counter()
                output, thinking, metrics, request_budget, errors = "", "", {}, {}, []
                revision = next(
                    (
                        m.get("digest")
                        for m in models
                        if m.get("name") == model or model in m.get("aliases", [])
                    ),
                    "unresolved",
                )
                status = "failed"
                residency = []
                try:
                    if composition_error:
                        raise ValueError(composition_error)
                    residency = (await manager.provider.get("/api/ps")).get("models", [])

                    async def watch_cancel():
                        await cancel.wait()
                        manager.cancel(request_id)

                    watcher = asyncio.create_task(watch_cancel())
                    stream = manager.generate(
                        request_id,
                        messages,
                        models,
                        task="chat",
                        pin=model,
                        profile=profile,
                        max_tokens=max_tokens,
                        think=think,
                        sampling=sampling,
                        include_runtime_context=False,
                    )
                    try:
                        async with asyncio.timeout(timeout_seconds):
                            async for event in stream:
                                if event["type"] == "start":
                                    revision = event["digest"]
                                    request_budget = {
                                        k: v
                                        for k, v in event.items()
                                        if k not in {"type", "request_id", "reason", "model", "digest"}
                                    }
                                elif event["type"] == "token":
                                    output += event["text"]
                                elif event["type"] == "thinking":
                                    thinking += event["text"]
                                elif event["type"] == "done":
                                    metrics = event["metrics"]
                                    status = (
                                        "output_limit"
                                        if metrics.get("done_reason") == "length"
                                        else "completed"
                                    )
                                elif event["type"] == "cancelled":
                                    status = "cancelled"
                                elif event["type"] == "error":
                                    errors.append(event.get("error", "Unknown inference error"))
                    finally:
                        watcher.cancel()
                        await asyncio.gather(watcher, return_exceptions=True)
                        await stream.aclose()
                except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
                score = score_evaluation(case, output)
                if status != "completed" or errors:
                    score.update(task_success=False)
                    if status != "completed":
                        score["accuracy"] = None
                    if cancel.is_set():
                        status = "cancelled"
                record = {
                    "run_id": run_id,
                    "request_id": request_id,
                    "case_id": case["id"],
                    "variant": variant,
                    "repetition": repetition + 1,
                    "status": status,
                    "model": model,
                    "model_revision": revision,
                    "settings": {
                        "profile": profile,
                        "requested_max_tokens": max_tokens,
                        "think": think,
                        "sampling": sampling,
                        "actual_options": metrics.get("options"),
                    },
                    "latency_seconds": time.perf_counter() - start,
                    "instruction_tokens": composition.tokens if composition else 0,
                    "prompt_hashes": (
                        {a["id"]: a["sha256"] for a in composition.assets} if composition else {}
                    ),
                    "composition": composition.metadata() if composition else None,
                    "request_budget": request_budget,
                    "metrics": metrics,
                    "errors": errors,
                    "resident_model_digests_before": [m.get("digest") for m in residency],
                    "response": output,
                    "reasoning_bytes": len(thinking.encode()),
                    "input_sha256": sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                    **score,
                }
                records.append(record)
                if on_record:
                    callback = on_record(record)
                    if inspect.isawaitable(callback):
                        await callback
                if status == "cancelled" or cancel.is_set():
                    return {**summarize_evaluations(records), "run_id": run_id, "status": "cancelled"}
    return {
        **summarize_evaluations(records),
        "run_id": run_id,
        "status": (
            "completed" if all(r["status"] == "completed" for r in records) else "completed_with_failures"
        ),
    }
