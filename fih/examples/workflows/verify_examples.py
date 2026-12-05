"""Execute the shipped fixtures through the real CLI and retain reviewable evidence.

Run with the FORGE environment: python verify_examples.py --output-dir NEW_DIR.
The output directory must not already exist. No model inference is required.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    fixtures = Path(__file__).resolve().parent
    root = fixtures.parents[2]
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Synthetic software acceptance, not model intelligence, predictive quality or investment performance.",
        "environment": {"python": sys.version, "executable": sys.executable, "cwd": str(root)},
        "fixture_hashes": {p.name: sha(p) for p in sorted(fixtures.iterdir()) if p.is_file()},
        "runs": [],
        "checks": [],
    }

    def save():
        (output / "acceptance.json").write_text(json.dumps(evidence, indent=2) + "\n")

    def check(name, passed, detail):
        evidence["checks"].append({"name": name, "passed": bool(passed), "detail": detail})
        save()
        if not passed:
            raise AssertionError(name)

    def run(name, command, config, expected=0):
        argv = [sys.executable, "-m", "forge", *command, str(config), "--output-dir", str(output / name)]
        started = time.perf_counter()
        result = subprocess.run(argv, cwd=root, text=True, capture_output=True, timeout=150)
        (output / f"{name}.stdout.json").write_text(result.stdout)
        (output / f"{name}.stderr.txt").write_text(result.stderr)
        record = {
            "name": name,
            "argv": argv,
            "exit_code": result.returncode,
            "seconds": time.perf_counter() - started,
            "stdout": str(output / f"{name}.stdout.json"),
            "stderr": str(output / f"{name}.stderr.txt"),
        }
        evidence["runs"].append(record)
        check(name + "_exit_code", result.returncode == expected, record)
        return json.loads(result.stdout) if expected == 0 else result

    math_report = run("math", ["math", "verify"], fixtures / "math-integral.json")
    ml_report = run("ml", ["ml", "run"], fixtures / "ml-regression.json")
    finance_report = run("finance", ["finance", "backtest"], fixtures / "finance-momentum.json")
    leaked = run("ml-leak", ["ml", "run"], fixtures / "ml-leak-rejected.json", expected=1)
    check(
        "future_feature_rejected_without_artifacts",
        "Future information leakage" in leaked.stderr
        and not (output / "ml-leak").exists()
        and not leaked.stdout,
        {"stderr": leaked.stderr, "artifact_directory_exists": (output / "ml-leak").exists()},
    )

    result = math_report["results"]
    check(
        "integral_derivative_and_independent_numeric_check",
        result["verified"]
        and result["derivative_residual"] == "0"
        and abs(result["numerical_value"] - (math.exp(2) + 1)) < 1e-9,
        result,
    )
    result = ml_report["results"]
    check(
        "chronological_train_only_fit",
        result["split_rows"] == {"train": 48, "validation": 16, "test": 16}
        and result["fitted_model"]["scaler_mean"][0] == 23.5
        and result["row_ids"]["train"] == list(map(str, range(48)))
        and result["row_ids"]["test"] == list(map(str, range(64, 80)))
        and result["test"]["rmse"] < 0.01,
        {k: result[k] for k in ["split_rows", "test", "baseline_test", "selected_alpha", "fitted_model"]},
    )

    with (fixtures / "finance-synthetic.csv").open(newline="") as file:
        prices = list(csv.DictReader(file))
    result = finance_report["results"]
    indices = {p["date"]: i for i, p in enumerate(prices)}
    timing = all(
        indices[t["date"]] == indices[t["signal_date"]] + 1
        and t["reference_open"] == float(prices[indices[t["date"]]]["open"])
        for t in result["trades"]
    )
    check("close_signal_next_open_fill", bool(result["trades"]) and timing, result["trades"])
    cash, shares, fees = 10000.0, 0.0, 0.0
    for trade in result["trades"]:
        sign = 1 if trade["side"] == "buy" else -1
        shares += sign * trade["shares"]
        cash -= sign * trade["shares"] * trade["fill_price"] + trade["fee"]
        fees += trade["fee"]
    ledger_equity = cash + shares * float(prices[-1]["close"])
    baseline_equity = 10000 / (float(prices[0]["open"]) * 1.001 * 1.0005) * float(prices[-1]["close"])
    check(
        "independent_ledger_and_buy_hold_accounting",
        abs(ledger_equity - result["full"]["ending_equity"]) < 1e-8
        and abs(fees - result["full"]["fees"]) < 1e-8
        and abs(baseline_equity - result["baseline"]["ending_equity"]) < 1e-8,
        {"ledger_equity": ledger_equity, "baseline_equity": baseline_equity, "fees": fees},
    )
    check(
        "heldout_boundary",
        result["heldout"]["observations"] == 20 and result["heldout"]["start_date"] == prices[60]["date"],
        result["heldout"],
    )

    for kind, report, command in [
        ("math", math_report, ["math", "verify"]),
        ("ml", ml_report, ["ml", "run"]),
        ("finance", finance_report, ["finance", "backtest"]),
    ]:
        replay = run(kind + "-replay", command, Path(report["artifacts"]["config"]))
        check(
            kind + "_frozen_replay_identical",
            replay["results"] == report["results"],
            {
                "results_equal": replay["results"] == report["results"],
                "original_dataset_hash": report["provenance"].get("dataset_sha256"),
                "replay_dataset_hash": replay["provenance"].get("dataset_sha256"),
            },
        )
        for artifact in ["dataset", "predictions", "equity", "trades"]:
            if artifact in report["artifacts"]:
                check(
                    kind + "_" + artifact + "_replay_hash",
                    sha(Path(report["artifacts"][artifact])) == sha(Path(replay["artifacts"][artifact])),
                    {"sha256": sha(Path(report["artifacts"][artifact]))},
                )

    evidence["passed"] = all(check["passed"] for check in evidence["checks"])
    evidence["file_hashes"] = {
        str(p.relative_to(output)): sha(p)
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "acceptance.json"
    }
    save()
    print(
        json.dumps(
            {
                "passed": evidence["passed"],
                "checks": len(evidence["checks"]),
                "evidence": str(output / "acceptance.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
