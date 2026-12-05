from __future__ import annotations

import math
from datetime import datetime, timezone


def timestamp(value):
    try:
        number = float(value)
        if math.isfinite(number):
            return ("numeric", number)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("timestamps must be finite numeric values or ISO 8601 dates/times") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return ("datetime", parsed.timestamp())


def experiment(config, rows):
    import numpy as np
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (
        accuracy_score,
        brier_score_loss,
        log_loss,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(rows)
    if n < 30:
        raise ValueError(
            "ML requires at least 30 observations; tiny samples do not support this three-way evaluation"
        )
    features, target = config["features"], config["target"]
    required = (
        set(features + [target])
        | {v for v in [config["row_id"], config["timestamp"], config["group"]] if v}
        | set(config["feature_timestamps"].values())
    )
    if not required.issubset(rows[0]):
        raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(required - set(rows[0]))))
    row_ids = [row[config["row_id"]] if config["row_id"] else str(i) for i, row in enumerate(rows)]
    if len(set(row_ids)) != n:
        raise ValueError("Duplicate row IDs: row_id must identify unique observations")
    times = [timestamp(row[config["timestamp"]]) for row in rows] if config["timestamp"] else None
    if times and len({t[0] for t in times}) > 1:
        raise ValueError("Mixed numeric and datetime prediction timestamps")
    for feature, column in config["feature_timestamps"].items():
        for i, row in enumerate(rows):
            available = timestamp(row[column])
            if available[0] != times[i][0] or available[1] > times[i][1]:
                raise ValueError(
                    f"Future information leakage: {feature} is unavailable at prediction for row {row_ids[i]}"
                )
    try:
        X = np.array(
            [[float(row[name]) if row[name].strip() else np.nan for name in features] for row in rows]
        )
        y = (
            np.array([float(row[target]) for row in rows])
            if config["task"] == "regression"
            else np.array([row[target] for row in rows])
        )
    except ValueError as exc:
        raise ValueError("Features must be numeric or blank; regression targets must be numeric") from exc
    if np.isinf(X).any() or (config["task"] == "regression" and not np.isfinite(y).all()):
        raise ValueError("Infinite features or missing/non-finite targets are not supported")
    if config["task"] == "classification" and (any(not value for value in y) or not 2 <= len(set(y)) <= 50):
        raise ValueError("Classification requires 2..50 nonempty classes")
    for j, name in enumerate(features):
        try:
            target_numeric = np.array([float(row[target]) for row in rows])
        except ValueError:
            break
        if np.array_equal(X[:, j], target_numeric):
            raise ValueError(f"target leakage: feature {name} duplicates target exactly")
    indices = np.arange(n)
    seed = config["seed"]
    if config["split"] == "chronological":
        order = np.array(sorted(indices, key=lambda i: times[i][1]))
        a, b, gap = int(n * 0.6), int(n * 0.8), config["gap_rows"]
        train, validation, test = order[: max(0, a - gap)], order[a : max(a, b - gap)], order[b:]
        if times[order[a - 1]][1] == times[order[a]][1] or times[order[b - 1]][1] == times[order[b]][1]:
            raise ValueError(
                "Temporal split cuts simultaneous observations; choose grouped data or distinct decision timestamps"
            )
    elif config["split"] == "grouped":
        groups = np.array([row[config["group"]] for row in rows])
        if len(set(groups)) < 5:
            raise ValueError("Grouped evaluation requires at least five entities")
        rest, test = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(indices, groups=groups)
        )
        tr, va = next(
            GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 1).split(
                rest, groups=groups[rest]
            )
        )
        train, validation = rest[tr], rest[va]
    else:
        stratify = y if config["task"] == "classification" else None
        rest, test = train_test_split(indices, test_size=0.2, random_state=seed, stratify=stratify)
        train, validation = train_test_split(
            rest, test_size=0.25, random_state=seed + 1, stratify=y[rest] if stratify is not None else None
        )
    partitions = {"train": train, "validation": validation, "test": test}
    if min(map(len, partitions.values())) < 5:
        raise ValueError("Each partition needs at least five observations after any temporal gap")
    if np.isnan(X[train]).all(axis=0).any():
        raise ValueError("A feature is entirely missing in training; no training-only imputation is possible")
    if config["task"] == "classification" and set(y[train]) != set(y):
        raise ValueError(
            "Training partition does not contain every class; this evaluation cannot estimate unseen-class behavior"
        )
    fingerprints = {}
    for label, indices in partitions.items():
        for i in indices:
            fingerprint = tuple("missing" if math.isnan(v) else float(v) for v in X[i]) + (str(y[i]),)
            if fingerprint in fingerprints and fingerprints[fingerprint] != label:
                raise ValueError(
                    "Duplicate observation contamination across train/validation/test partitions"
                )
            fingerprints[fingerprint] = label
    group_sets = {}
    if config["group"]:
        group_sets = {
            label: sorted({rows[i][config["group"]] for i in part}) for label, part in partitions.items()
        }
        if any(
            set(group_sets[a]) & set(group_sets[b])
            for a, b in [("train", "test"), ("train", "validation"), ("validation", "test")]
        ):
            raise ValueError(
                "Entity leakage: declared groups cross evaluation partitions; use a grouped split"
            )

    def metrics(model, part):
        prediction = model.predict(X[part])
        if config["task"] == "regression":
            return {
                "rmse": float(math.sqrt(mean_squared_error(y[part], prediction))),
                "mae": float(mean_absolute_error(y[part], prediction)),
                "r2": float(r2_score(y[part], prediction)),
            }
        probability = model.predict_proba(X[part])
        result = {
            "accuracy": float(accuracy_score(y[part], prediction)),
            "log_loss": float(log_loss(y[part], probability, labels=model.classes_)),
        }
        if len(model.classes_) == 2:
            result["brier_score"] = float(
                brier_score_loss((y[part] == model.classes_[1]).astype(int), probability[:, 1])
            )
        return result

    trials, candidates = [], []
    for alpha in config["alphas"]:
        estimator = (
            Ridge(alpha=alpha)
            if config["task"] == "regression"
            else LogisticRegression(C=1 / alpha, max_iter=1000, random_state=seed)
        )
        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("estimator", estimator),
            ]
        )
        pipeline.fit(X[train], y[train])
        score = metrics(pipeline, validation)
        trials.append({"alpha": alpha, "validation": score})
        candidates.append(pipeline)
    score_name = "rmse" if config["task"] == "regression" else "log_loss"
    best = min(range(len(trials)), key=lambda i: trials[i]["validation"][score_name])
    model = candidates[best]
    # No refit on test or validation: exact selected training-fitted pipeline is evaluated once.
    test_metrics = metrics(model, test)
    baseline = (
        DummyRegressor(strategy="mean")
        if config["task"] == "regression"
        else DummyClassifier(strategy="prior")
    )
    baseline.fit(X[train], y[train])
    baseline_metrics = metrics(baseline, test)
    prediction_rows = []
    for label, indices in partitions.items():
        predictions = model.predict(X[indices])
        for index, pred in zip(indices, predictions):
            prediction_rows.append(
                {
                    "row_id": row_ids[index],
                    "partition": label,
                    "actual": float(y[index]) if config["task"] == "regression" else str(y[index]),
                    "prediction": float(pred) if config["task"] == "regression" else str(pred),
                }
            )
    estimator, scaler, imputer = (
        model.named_steps["estimator"],
        model.named_steps["scaler"],
        model.named_steps["imputer"],
    )
    fitted = {
        "type": type(estimator).__name__,
        "features": features,
        "imputer_medians": imputer.statistics_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coefficients": estimator.coef_.tolist(),
        "intercept": np.asarray(estimator.intercept_).tolist(),
        "classes": model.classes_.tolist() if config["task"] == "classification" else None,
    }
    if config["task"] == "regression":
        failures = sorted(
            [row for row in prediction_rows if row["partition"] == "test"],
            key=lambda row: abs(row["actual"] - row["prediction"]),
            reverse=True,
        )[:10]
    else:
        failures = [
            row
            for row in prediction_rows
            if row["partition"] == "test" and row["actual"] != row["prediction"]
        ][:10]
    result = {
        "split_rows": {name: len(part) for name, part in partitions.items()},
        "row_ids": {name: [row_ids[i] for i in part] for name, part in partitions.items()},
        "groups": group_sets,
        "selected_alpha": trials[best]["alpha"],
        "validation_trials": trials,
        "test": test_metrics,
        "baseline_test": baseline_metrics,
        "fitted_model": fitted,
        "representative_test_errors": failures,
        "missing_feature_values": int(np.isnan(X).sum()),
        "training_rule": "All imputation, scaling and estimator fitting use train only. Validation chooses alpha. Final test is evaluated once after selection.",
        "leakage_checks": [
            "declared feature availability",
            "supplied feature timestamps <= prediction time",
            "target duplication",
            "unique row IDs",
            "cross-partition duplicate observations",
            "declared entity disjointness",
            "chronological boundaries/gap when selected",
        ],
    }
    limitations = [
        "Synthetic fixtures test pipeline correctness, not predictive usefulness.",
        "Feature availability declarations are user assertions. Unknown semantics, revised data, causal leakage and unreported entities cannot be inferred automatically.",
        "One held-out split is not a robust estimate of generalization variance. No causal claim or production-readiness claim is made.",
        "Only numeric input features and bounded linear models are supported. No tuning uses the final test; repeated manual configurations can still overfit that test.",
        "Saved model parameters are JSON, not executable pickle. Row gaps are observation counts and must be chosen from the actual label information horizon.",
    ]
    return {"results": result, "tables": {"predictions": prediction_rows}, "limitations": limitations}
