"""Read-only machine inspection. Never reads identifiers or user documents."""

from __future__ import annotations
import csv, io, json, os, platform, shutil, subprocess
from datetime import datetime, timezone
from pathlib import Path
import psutil

GIB = 2**30


def command(args, timeout=3):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def gpu_status():
    raw = command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,memory.used,driver_version,power.draw,power.limit,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = []
    if raw:
        for row in csv.reader(io.StringIO(raw)):
            row = [x.strip() for x in row]

            def number(i, scale=1):
                try:
                    return float(row[i]) * scale
                except ValueError:
                    return None

            gpus.append(
                {
                    "name": row[0],
                    "memory_kind": "dedicated",
                    "memory_total_bytes": number(1, 2**20),
                    "memory_free_bytes": number(2, 2**20),
                    "memory_used_bytes": number(3, 2**20),
                    "driver": row[4],
                    "power_watts": number(5),
                    "power_limit_watts": number(6),
                    "temperature_c": number(7),
                    "utilization_percent": number(8),
                }
            )
    return gpus


def resources(data_dir=Path(".")):
    mem = psutil.virtual_memory()
    swap = psutil.swap_memory()
    disk = shutil.disk_usage(data_dir)
    sensors = {}
    try:
        for key, values in psutil.sensors_temperatures().items():
            sensors[key] = [
                {"label": v.label, "current_c": v.current, "high_c": v.high, "critical_c": v.critical}
                for v in values
            ]
    except (AttributeError, OSError):
        pass
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "memory": {
            "total_bytes": mem.total,
            "available_bytes": mem.available,
            "used_bytes": mem.total - mem.available,
            "percent": mem.percent,
        },
        "swap": {
            "total_bytes": swap.total,
            "used_bytes": swap.used,
            "sin_bytes": swap.sin,
            "sout_bytes": swap.sout,
        },
        "disk": {"total_bytes": disk.total, "free_bytes": disk.free},
        "cpu_percent": psutil.cpu_percent(),
        "gpus": gpu_status(),
        "temperatures": sensors,
    }


def inspect_hardware(data_dir=Path(".")):
    r = resources(data_dir)
    virt = command(["systemd-detect-virt"])
    container = any(Path(x).exists() for x in ["/.dockerenv", "/run/.containerenv"])
    vendor = read("/sys/class/dmi/id/sys_vendor")
    product = read("/sys/class/dmi/id/product_name")
    cpuinfo = read("/proc/cpuinfo") or ""
    flags = []
    model = platform.processor()
    for line in cpuinfo.split("\n\n")[0].splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
        if line.startswith("flags"):
            flags = line.split(":", 1)[1].split()
    environment = (
        "container"
        if container
        else ("virtual_machine" if virt else ("physical_machine" if vendor and product else "unknown"))
    )
    r.update(
        {
            "schema_version": 1,
            "environment": {
                "kind": environment,
                "virtualization": virt or "none detected",
                "vendor": vendor,
                "product": product,
                "is_laptop": bool(product and ("Nitro" in product or "Book" in product)),
                "evidence": "DMI vendor/product, virtualization detector and container markers; no serial identifiers collected",
            },
            "os": {
                "name": platform.system(),
                "release": platform.release(),
                "distribution": read("/etc/os-release"),
                "architecture": platform.machine(),
            },
            "cpu": {
                "model": model,
                "physical_cores": psutil.cpu_count(logical=False),
                "logical_cores": os.cpu_count(),
                "instruction_flags": flags,
            },
            "power_mode": read("/sys/firmware/acpi/platform_profile") or command(["powerprofilesctl", "get"]),
            "backends": {
                "cpu": {
                    "status": "confirmed",
                    "instructions": [x for x in ["avx2", "avx512f", "fma"] if x in flags],
                },
                "cuda": {"status": "driver_confirmed_runtime_test_required" if r["gpus"] else "unknown"},
                "metal": {"status": "not_applicable" if platform.system() != "Darwin" else "unknown"},
                "rocm": {"status": "unverified"},
                "vulkan": {"status": "unverified"},
            },
            "unknowns": [
                "Sustained thermal limit until sampled under load",
                "CPU/GPU power budget sharing",
                "Vendor NPU inference compatibility",
            ],
        }
    )
    return r


def estimate_capacity(model, hardware, context=4096):
    """Conservative planning envelope; artifact and sampled residency supersede it.

    GPU offload is allowed but system and device memory stay separate. KV estimate
    defaults to a conservative per-token envelope for uninspected architectures.
    """
    size = int(model.get("size", 0))
    details = model.get("details", {})
    family = details.get("family", "")
    kv_per_token = 131072 if family not in {"qwen35", "qwen3next"} else 65536
    kv = context * kv_per_token
    gpu = hardware.get("gpus", [])
    gpu_budget = (
        max(
            0,
            min(
                int(gpu[0]["memory_total_bytes"]),
                int(gpu[0].get("memory_free_bytes", gpu[0]["memory_total_bytes"])),
            )
            - int(0.7 * GIB),
        )
        if gpu
        else 0
    )
    gpu_required = min(size + kv + int(0.6 * GIB), gpu_budget)
    host_kv = max(0, kv - max(0, gpu_budget - int(0.6 * GIB)))
    offload = max(0, gpu_budget - kv - int(0.6 * GIB))
    host_weights = max(0, size - offload)
    # Pinned host buffers, model metadata, Python app, transient allocation reserve.
    system_required = host_weights + host_kv + int(1.25 * GIB) + (int(0.25 * GIB) if gpu else 0)
    calibration = model.get("measured_capacity", {})
    calibrated = bool(
        calibration
        and gpu
        and gpu[0].get("name") == calibration.get("gpu_name")
        and int(gpu[0]["memory_total_bytes"]) == calibration.get("vram_bytes")
        and context <= calibration.get("max_context", 0)
        and calibration.get("native_gpu_bytes", 0) <= gpu_budget
    )
    if calibrated:
        host_weights = calibration["native_host_bytes"]
        system_required = host_weights + int(1.25 * GIB)
        gpu_required = calibration["native_gpu_bytes"]
    available = hardware.get("memory", {}).get("available_bytes", 0)
    headroom = 2 * GIB
    if system_required + headroom > available:
        classification = "impractical"
    elif host_weights > 0.4 * GIB or system_required + headroom + GIB > available:
        classification = "marginal"
    else:
        classification = "comfortable"
    return {
        "classification": classification,
        "estimate": True,
        "calibration_evidence": calibration.get("evidence") if calibrated else None,
        "context": context,
        "weight_bytes": size,
        "kv_cache_bytes": kv,
        "kv_assumption_bytes_per_token": kv_per_token,
        "gpu_required_bytes": gpu_required,
        "system_required_bytes": int(system_required),
        "os_headroom_bytes": headroom,
        "temporary_download_bytes": size,
        "notes": "Planning envelope, not a peak measurement. Calibrated entries use exact native allocated host/GPU pools plus transient host reserve; otherwise generic KV/offload estimates apply. Partial offload may reduce throughput. mmap page cache is reclaimable; weight files are not a second permanent allocation.",
    }


if __name__ == "__main__":
    print(json.dumps(inspect_hardware(), indent=2))
