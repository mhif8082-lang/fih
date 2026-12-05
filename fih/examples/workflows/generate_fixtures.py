"""Regenerate the small, entirely synthetic FORGE workflow examples.

No network, market data, personal data, or model weights are used. The formulas
and dates are fixtures for software verification, not forecasts or an edge.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import date, timedelta
from pathlib import Path


def write_json(root, name, value):
    (root / name).write_text(json.dumps(value, indent=2) + "\n")


def write_csv(root, name, fields, rows):
    with (root / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    write_json(
        root,
        "math-integral.json",
        {
            "task": "integral",
            "expression": "x*exp(x)",
            "variable": "x",
            "bounds": [0, 2],
            "synthetic": True,
            "description": "Analytic fixture: integral from 0 to 2 is exp(2)+1. Check by differentiation and independent SciPy quadrature.",
        },
    )
    rows = [
        {
            "row": i,
            "decision_time": i,
            "x_available": i - 1,
            "z_available": i,
            "x": i,
            "z": (i % 7) - 3,
            "y": 2 * i + 3 * ((i % 7) - 3) + 7,
        }
        for i in range(80)
    ]
    fields = ["row", "decision_time", "x_available", "z_available", "x", "z", "y"]
    write_csv(root, "ml-synthetic.csv", fields, rows)
    leaked = [dict(row) for row in rows]
    leaked[65]["x_available"] = 66
    write_csv(root, "ml-leaked.csv", fields, leaked)
    ml = {
        "dataset": "ml-synthetic.csv",
        "task": "regression",
        "target": "y",
        "features": ["x", "z"],
        "row_id": "row",
        "split": "chronological",
        "timestamp": "decision_time",
        "seed": 13,
        "alphas": [0.001, 1.0],
        "feature_availability": {"x": "at_prediction", "z": "at_prediction"},
        "feature_timestamps": {"x": "x_available", "z": "z_available"},
        "synthetic": True,
        "description": "Synthetic linear response y=2*x+3*z+7; 48/16/16 chronological train/validation/test rows. Publication timestamps are checked before fitting.",
    }
    write_json(root, "ml-regression.json", ml)
    write_json(
        root,
        "ml-leak-rejected.json",
        {
            **ml,
            "dataset": "ml-leaked.csv",
            "description": "DELIBERATE INVALID FIXTURE: x for row65 becomes available at66, after decision time65. This run must fail before producing experiment artifacts.",
        },
    )
    prices, day = [], date(2025, 1, 2)
    while len(prices) < 80:
        if day.weekday() < 5:
            i = len(prices)
            close = 100 + 0.25 * i + 5 * math.sin(i / 4) + 2 * math.sin(i / 1.9)
            prior_close = prices[-1]["close"] if prices else 100
            open_ = prior_close * (1 + 0.004 * math.sin(i * 0.63))
            prices.append({"date": day.isoformat(), "open": round(open_, 6), "close": round(close, 6)})
        day += timedelta(days=1)
    write_csv(root, "finance-synthetic.csv", ["date", "open", "close"], prices)
    write_json(
        root,
        "finance-momentum.json",
        {
            "dataset": "finance-synthetic.csv",
            "strategy": "momentum",
            "lookback": 5,
            "initial_cash": 10000,
            "fee_bps": 5,
            "slippage_bps": 10,
            "heldout_start": prices[60]["date"],
            "annualization": 252,
            "currency": "USD",
            "price_basis": "raw_no_corporate_actions",
            "variant_id": "synthetic-prespecified-v1",
            "synthetic": True,
            "description": "Entirely invented 80-weekday OHLC fixture. Fixed5-bar close momentum, next observed open fills,5bps commission and10bps adverse slippage, final20 observations held out. Calendar excludes weekends but does not model exchange holidays.",
        },
    )


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent)
