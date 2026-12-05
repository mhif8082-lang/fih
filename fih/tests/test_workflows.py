import csv
import json
from pathlib import Path

import pytest


def config(tmp_path, name, payload):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(payload))
    return path


def dataset(tmp_path, rows, fields, name="data.csv"):
    path = tmp_path / name
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_symbolic_integral_has_independent_derivative_and_numerical_check(tmp_path):
    from fih.workflows import run_math

    result = run_math(
        config(
            tmp_path,
            "math",
            {"task": "integral", "expression": "x*exp(x)", "variable": "x", "bounds": [0, 2]},
        )
    )
    assert result["results"]["derivative_residual"] == "0"
    assert result["results"]["verified"] is True
    assert result["results"]["numerical_value"] == pytest.approx(8.38905609893, abs=1e-9)
    assert Path(result["artifacts"]["report"]).exists()
    assert result["provenance"]["config_sha256"]


def test_symbolic_parser_cannot_execute_python(tmp_path):
    from fih.workflows import run_math

    marker = tmp_path / "executed"
    path = config(
        tmp_path,
        "bad",
        {"task": "identity", "left": f"__import__('pathlib').Path('{marker}').touch()", "right": "0"},
    )
    with pytest.raises(ValueError, match="expression|Unsupported|allowed"):
        run_math(path)
    assert not marker.exists()


def ml_config(tmp_path, **updates):
    rows = [{"row": i, "x": i, "z": (i % 7) - 3, "y": 2 * i + 3 * ((i % 7) - 3) + 7} for i in range(80)]
    path = dataset(tmp_path, rows, ["row", "x", "z", "y"])
    payload = {
        "dataset": str(path),
        "target": "y",
        "features": ["x", "z"],
        "row_id": "row",
        "task": "regression",
        "split": "chronological",
        "timestamp": "row",
        "seed": 13,
        "alphas": [0.001, 1.0],
        "feature_availability": {"x": "at_prediction", "z": "at_prediction"},
        "synthetic": True,
    }
    payload.update(updates)
    return config(tmp_path, "ml", payload)


def test_ml_pipeline_has_heldout_test_train_only_scaler_and_reproducible_results(tmp_path):
    from fih.workflows import run_ml

    path = ml_config(tmp_path)
    a = run_ml(path)
    b = run_ml(path)
    assert a["results"]["test"]["rmse"] < 0.01
    assert a["results"]["test"] == b["results"]["test"]
    assert a["results"]["split_rows"] == {"train": 48, "validation": 16, "test": 16}
    assert a["results"]["fitted_model"]["scaler_mean"][0] == pytest.approx(23.5)
    assert set(a["results"]["row_ids"]["train"]).isdisjoint(a["results"]["row_ids"]["test"])
    assert a["results"]["selected_alpha"] == 0.001
    assert a["provenance"]["dataset_sha256"]
    assert Path(a["artifacts"]["predictions"]).exists()


def test_ml_rejects_post_outcome_feature(tmp_path):
    from fih.workflows import run_ml

    path = ml_config(tmp_path, feature_availability={"x": "after_outcome", "z": "at_prediction"})
    with pytest.raises(ValueError, match="availability|leak"):
        run_ml(path)


def test_ml_detects_duplicated_target_and_partition_contamination(tmp_path):
    from fih.workflows import run_ml

    path = ml_config(tmp_path, features=["y"], feature_availability={"y": "at_prediction"})
    with pytest.raises(ValueError, match="target|leak"):
        run_ml(path)
    rows = [{"row": i, "x": i % 10, "y": (i % 10) ** 2} for i in range(60)]
    data = dataset(tmp_path, rows, ["row", "x", "y"], "duplicates.csv")
    path = config(
        tmp_path,
        "duplicate",
        {
            "dataset": str(data),
            "target": "y",
            "features": ["x"],
            "row_id": "row",
            "timestamp": "row",
            "task": "regression",
            "split": "chronological",
            "feature_availability": {"x": "at_prediction"},
        },
    )
    with pytest.raises(ValueError, match="Duplicate|contamination"):
        run_ml(path)


def test_grouped_split_keeps_entities_separate(tmp_path):
    from fih.workflows import run_ml

    rows = [{"id": i, "entity": i // 3, "x": i + 0.1, "y": 4 * i + (i % 3)} for i in range(90)]
    data = dataset(tmp_path, rows, ["id", "entity", "x", "y"])
    path = config(
        tmp_path,
        "grouped",
        {
            "dataset": str(data),
            "target": "y",
            "features": ["x"],
            "row_id": "id",
            "task": "regression",
            "split": "grouped",
            "group": "entity",
            "seed": 13,
            "feature_availability": {"x": "at_prediction"},
        },
    )
    result = run_ml(path)["results"]
    groups = result["groups"]
    assert set(groups["train"]).isdisjoint(groups["test"])
    assert set(groups["validation"]).isdisjoint(groups["test"])


def test_finance_uses_next_open_fills_and_charges_both_sides(tmp_path):
    from fih.workflows import run_backtest

    rows = [
        {"date": f"2025-01-{i+1:02}", "open": o, "close": c}
        for i, (o, c) in enumerate([(100, 100), (100, 110), (120, 90), (80, 80), (80, 80), (80, 80)])
    ]
    data = dataset(tmp_path, rows, ["date", "open", "close"])
    path = config(
        tmp_path,
        "finance",
        {
            "dataset": str(data),
            "strategy": "momentum",
            "lookback": 1,
            "initial_cash": 1000,
            "fee_bps": 10,
            "slippage_bps": 0,
            "heldout_start": "2025-01-04",
            "synthetic": True,
        },
    )
    report = run_backtest(path)
    trades = report["results"]["trades"]
    assert trades[0]["signal_date"] == "2025-01-02"
    assert trades[0]["date"] == "2025-01-03"
    assert trades[0]["reference_open"] == 120
    assert trades[1]["date"] == "2025-01-04"
    # All cash buys shares including fee, then sells at 80 less exit fee.
    assert report["results"]["full"]["ending_equity"] == pytest.approx((1000 / 1.001 / 120) * 80 * 0.999)
    assert report["results"]["heldout"]["start_date"] == "2025-01-04"
    assert report["results"]["baseline"]["ending_equity"] < 1000
    assert Path(report["artifacts"]["equity"]).exists()


def test_finance_rejects_unsorted_dates_and_negative_prices(tmp_path):
    from fih.workflows import run_backtest

    data = dataset(
        tmp_path,
        [{"date": "2025-01-02", "open": 1, "close": 1}, {"date": "2025-01-01", "open": 1, "close": 1}] * 5,
        ["date", "open", "close"],
    )
    path = config(tmp_path, "finance", {"dataset": str(data), "heldout_start": "2025-01-02"})
    with pytest.raises(ValueError, match="chronological|unique"):
        run_backtest(path)


def test_saved_config_replays_frozen_dataset_after_original_changes(tmp_path):
    from fih.workflows import run_ml

    path = ml_config(tmp_path)
    first = run_ml(path)
    (tmp_path / "data.csv").write_text("changed by user\n")
    second = run_ml(first["artifacts"]["config"])
    assert second["results"]["test"] == first["results"]["test"]
    assert second["provenance"]["dataset_sha256"] == first["provenance"]["dataset_sha256"]


def test_ml_checks_actual_feature_publication_time(tmp_path):
    from fih.workflows import run_ml

    rows = [
        {"id": i, "timestamp": i, "published": i + (1 if i == 40 else 0), "x": i, "y": 2 * i + 1}
        for i in range(80)
    ]
    data = dataset(tmp_path, rows, ["id", "timestamp", "published", "x", "y"])
    path = config(
        tmp_path,
        "future",
        {
            "dataset": str(data),
            "target": "y",
            "features": ["x"],
            "timestamp": "timestamp",
            "split": "chronological",
            "feature_availability": {"x": "at_prediction"},
            "feature_timestamps": {"x": "published"},
        },
    )
    with pytest.raises(ValueError, match="Future information leakage"):
        run_ml(path)


def test_classification_reports_probability_quality_against_baseline(tmp_path):
    from fih.workflows import run_ml

    rows = [
        {"id": i, "x": i - 59.5, "z": (i % 7) / 10, "y": "high" if i >= 60 else "low"} for i in range(120)
    ]
    data = dataset(tmp_path, rows, ["id", "x", "z", "y"])
    path = config(
        tmp_path,
        "classification",
        {
            "dataset": str(data),
            "task": "classification",
            "target": "y",
            "features": ["x", "z"],
            "split": "random",
            "seed": 41,
            "feature_availability": {"x": "at_prediction", "z": "at_prediction"},
        },
    )
    result = run_ml(path)["results"]
    assert result["test"]["accuracy"] > 0.9
    assert result["test"]["brier_score"] < result["baseline_test"]["brier_score"]


def test_math_rejects_singular_interval_and_checks_linear_system(tmp_path):
    from fih.workflows import run_math

    singular = config(tmp_path, "singular", {"task": "integral", "expression": "1/x", "bounds": [-1, 1]})
    with pytest.raises(ValueError, match="continuous|singular"):
        run_math(singular)
    linear = config(
        tmp_path, "linear", {"task": "linear_system", "matrix": [[3, 1], [1, 2]], "vector": [9, 8]}
    )
    result = run_math(linear)["results"]
    assert result["solution"] == pytest.approx([2, 3])
    assert result["exact_solution"] == ["2", "3"]
    assert result["verified"]


def test_workflow_cancellation_terminates_real_owned_worker(tmp_path, monkeypatch):
    import os
    import subprocess
    import threading
    import time
    from fih.workflows import run_math
    import fih.workflows.runner as runner

    launched = []
    actual_popen = subprocess.Popen

    def capture(*args, **kwargs):
        process = actual_popen(*args, **kwargs)
        launched.append(process)
        return process

    monkeypatch.setattr(runner.subprocess, "Popen", capture)
    cancel = threading.Event()
    timer = threading.Timer(0.05, cancel.set)
    path = config(tmp_path, "cancel", {"task": "integral", "expression": "x*exp(x)", "bounds": [0, 2]})
    output = tmp_path / "cancelled-run"
    start = time.monotonic()
    timer.start()
    try:
        with pytest.raises(ValueError, match="cancelled"):
            run_math(path, output_dir=output, cancel=cancel)
    finally:
        timer.cancel()
    assert time.monotonic() - start < 3
    assert launched and launched[0].poll() is not None
    with pytest.raises(ProcessLookupError):
        os.kill(launched[0].pid, 0)
    assert not output.exists()


def test_cancelled_workflow_stops_before_artifacts(tmp_path):
    import threading
    from fih.workflows import run_math

    cancel = threading.Event()
    cancel.set()
    path = config(
        tmp_path,
        "cancelled",
        {"task": "integral", "expression": "x*exp(x)", "variable": "x", "bounds": [0, 2]},
    )
    out = tmp_path / "output"
    with pytest.raises(ValueError, match="cancel"):
        run_math(path, output_dir=out, cancel=cancel)
    assert not out.exists()
