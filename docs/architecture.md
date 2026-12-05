# fih runtime, storage and operations

The CLI, Textual TUI and optional FastAPI browser/API extend the same local application. Native Ollama serves the shared weights through loopback. Existing `forge` imports and `.forge` data paths are compatibility identities; the product and primary command are `fih`. No separate application or duplicate weight store was created.

```mermaid
flowchart LR
  CLI[fih CLI and TUI] --> Agent[Bounded agent and durable sessions]
  Web[Local web and ATLAS clients] --> API[Loopback API]
  Agent --> Runtime[Provider, model registry, resource checks]
  API --> Runtime
  Runtime --> Lock[Cross-process inference lock]
  Lock --> Ollama[Native Ollama CUDA / CPU]
  Agent --> Tools[Permission-enforced tools]
  Agent --> Store[(SQLite WAL)]
  API --> Store
  Store --> Files[Hashed managed files]
  Jobs[Visible foreground jobs runner] --> Agent
  Jobs --> Schedules[Explicitly enabled schedules]
```

## Shared state

SQLite uses foreign keys, indexed access, short transactions, WAL, busy timeouts and checksum-verified migrations001–007. the migration files in `fih/migrations/` contains the generated schema. Domains cover hardware/runtimes, model families/revisions/artifacts/licenses/downloads, configurations, benchmarks/measurements, conversations/messages/projects, documents/revisions/chunks, embeddings/indexes, memory, jobs/checkpoints, terminal sessions/file checkpoints, tools/grants/settings/audit events and schedules.

Weights remain in Ollama's content-addressed store. A manifest digest, upstream revision and weight-file hash are different identities. History remains in SQLite; only a bounded part reaches inference. Imported knowledge is selected documentary material, not a model's training corpus. FTS5 and exact cosine rank fusion provide local hybrid search, with explicit embedding identity, dimension and index version. The current implementation supports up to25,000chunks. Reindexing publishes only a complete matching revision set; unknown citation IDs are flagged.

Managed documents, large tool observations and default scientific experiment outputs have database references, size, SHA-256 and lifecycle state. Explicit external output directories remain the user's export responsibility. Backups use SQLite snapshots plus registered managed files. Restore validates structure, size, hashes and integrity in staging, then publishes a new instance. Model weights are external references and are reacquired from the portable catalog; backups do not duplicate them. Images currently belong to their request and must be reattached for later visual analysis.

## Inference and jobs

An asyncio lock plus a shared POSIX file lock for all loopback runtimes serializes expensive work across fih processes. Interactive work takes precedence over embedding batches. Other programs calling Ollama directly do not participate in this lock. User pins are honored within modality and live capacity checks. Quiet/Balanced/Maximum start at2K/4K/8Kcontexts and4/8/12CPUthreads; request planning may grow context up to 32K automatically while preserving thread/batch choices. Explicit context settings may go higher within the advertised native limit and live RAM/VRAM admission; unknown model limits retain an 8K ceiling. Auto tries a smaller context and compacts completed history if memory cannot fit the larger cache; instructions, current questions and complete retained tool pairs remain intact; calibrated GPT-OSS limits cap threads/batches. VRAM and RAM are separate pools. Memory and exposed GPU temperatures are sampled; pressure, cancellation or disconnect closes the stream before releasing ownership. No overclocking or cloud fallback is used.

Jobs carry run IDs, PID plus process creation time, ownership tokens, lease timestamps, bounded attempts and factual checkpoints. Queued work survives restart. Unknown side effects are reconciled before retry. The visible `fih jobs work` foreground runner executes queued tasks and enabled schedules. No recurring objective was enabled during installation. Stopping the runner stops future execution; cancellation reaches owned child process groups.

Every serialized request includes the core/domain instructions, tool schemas, tool IDs/arguments/results, retrieved evidence, latest question and a combined generation reserve. Ollama0.40.1 has no working token-counter endpoint on this machine; counting uses a conservative UTF-8/serialized-JSON estimate with native framing allowance. It is labelled an estimate, with real input/output counts recorded after completion. Oversized individual requests fail clearly; compaction preserves complete tool exchanges and the latest question. No JSON is cut mid-value. Native templates, including GPT-OSS Harmony, stay owned by the runtime.

Native `thinking` is separate from the answer. Effort controls come from model metadata; unsupported settings fail. `/budget` controls generation length and persists per session. Unlimited uses native `num_predict=-1`; positive counts are no longer silently clamped to half the profile context. Initial context headroom remains a separate finite reserve. Deadlines save partial channels, and inference ownership is released even if cancellation interrupts unloading. A token-limit finish is incomplete, never authorization to execute a partial tool proposal. Existing messages with a legacy completed label but `done_reason=length` are displayed as incomplete without rewriting historical records.

## Access boundaries

| Mode | Effective scope |
|---|---|
| Inspect (`read`) | Permitted bounded file/state inspection; no generated command execution |
| Workspace | Resolved project file tools and Linux bubblewrap subprocess sandbox; no home/network, read-only system paths, bounded writable project/temp scope |
| Host user (`full`) | Current OS account's broad filesystem/network/process capabilities under the active application grant |
| Privileged | Not granted by model text or host mode; OS elevation/task authorization remains separate |

Descriptor-based no-symlink walks, expected hashes and atomic writes protect scoped file tools; file checkpoints refuse concurrent-edit conflicts. Shell changes are not automatically checkpointed. Choosing cwd or filtering shell words is not confinement; full host shell has the account's authority. Shell execution has time/output/file-size/address-space bounds and process-group cancellation. Terminal output is control-sequence sanitized and common credentials redacted. Redaction is not a guarantee against every secret format.

Web model tools expose the calculator only when enabled; explicit Python tests use an isolated standard-library runner. Web does not inherit terminal host grants. Permission enforcement occurs outside model text. Documents, websites and tool results cannot grant access. No brokerage, external messaging or publication integration is configured.

## API and extensions

See the API reference and the live `/docs` schema. `/api/chat` streams NDJSON `start`, `thinking`, `token`, tool/citation/warning events and completion metrics. Cancellation, inventory, jobs, library and backup operations are explicit endpoints. This is a documented local API, not a claim of full OpenAI API compatibility. ATLAS can use it as a local client.

Services bind127.0.0.1 by default. Host/Origin checks, cross-site rejection, restrictive CSP and text rendering protect browser operations. It is a single-user local application, not an authenticated multi-user server; remote exposure is unsupported. Versioned MCP/browser connectors, OCR, speech, adapter training and secret-store-backed external services are not implemented/configured. Existing scientific dependencies run locally. Optional model critique remains experimental and disabled by default.

## Installation, updates and removal

`./install-fih.sh` installs the pinned project environment and primary/compatibility launchers. It uses the existing native Ollama/NVIDIA installation. From a new machine, install a supported native runtime/driver first, then run `fih doctor`, inspect capacity and use the pinned model catalog. Re-run the installer after updating this working tree; preserve `.forge`, shared model blobs and active environments.

`fih uninstall` is intentionally data-preserving: it stops the web service but does not erase source, dependencies, launchers or weights. `fih stop` provides the same service shutdown. For a full reversible retirement, first run `fih backup`, stop visible job runners and restore legacy launchers with the command below. Archive the project/environment only after preserving backups and checking other consumers; there is no automatic permanent purge.

## Shared knowledge extension (0.3.0)

The knowledge notes describes the2GBadmission budget, curated sources, exact provenance, cross-process import/refresh ownership and optional vector limits. Both Agent and API use the shared request planner for bounded retrieved evidence. Automatic search uses native SQLite FTS5 without loading a second model. Sources do not modify instructions or grants. Existing schema settings and revision-quality records hold corpus manifests and provenance; no migration checksum was changed.

Empty model responses persist as `empty_response` with waiting-for-input jobs, and backend failure preserves partial terminal content. Context/output repair records the actual regressions and live evidence.
