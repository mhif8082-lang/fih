# Local benchmark and compatibility

## Reproduce the run

With FIH installed, Ollama running, and bubblewrap available on Linux:

```sh
ollama pull qwen3.5:4b
bench_dir=$(mktemp -d)
fih --data-dir "$bench_dir" benchmark --models qwen3.5:4b --repetitions 3 > benchmark.json
```

Compare the suite hash, model manifest digest, runtime, and configuration in
the reports before comparing results. An Ollama tag can point to newer weights.
The runner unloads its selected model for the cold probe. Avoid running it on
an Ollama instance during other inference jobs.

## Measured on one laptop

| Item | Result |
|---|---|
| OS and hardware | Ubuntu 26.04.1 LTS, Ryzen 7 8845HS, 14.4 GiB RAM, RTX 3050 Laptop GPU with 6 GiB VRAM |
| Runtime and model | Ollama 0.40.14-fih1, Qwen3.5 4B Q4_K_M |
| Profile | Balanced, 4,096 context, seed 42, native thinking off |
| Warm generation | 38.2 tokens/s mean across three probes |
| First token | 7.43 s cold, 0.108 s mean warm |
| Objective tasks | 5 of 7 passed. Arithmetic and the non-mutation check in the Python task failed. |

The [measurement record](benchmarks/rtx3050-qwen35-4b.json) includes timing
samples, all task outcomes, and the tested runtime and model identities.
This is a small smoke suite measured on one Linux laptop. It establishes
neither comparative model rankings nor performance on other GPUs. Linux CI
checks application behavior and sandbox boundaries without requiring a GPU.
macOS, native Windows, WSL, and other hardware configurations have no
compatibility result in this report.

## Run the security regressions

```sh
python -m pip install '.[dev]'
python -m pytest -q -ra fih/tests/test_approvals.py fih/tests/test_hardening.py \
  fih/tests/test_host_tools.py fih/tests/test_tools.py fih/tests/test_web_tools.py
```

These tests cover permission enforcement, confined file and shell behavior,
checkpoint conflicts, approval decisions, and network boundaries. See the
[security model](security.md) for scope and limitations.
