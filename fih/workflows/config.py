from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class BaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    synthetic: bool = False
    description: str = Field(default="", max_length=2000)
    timeout_seconds: int = Field(default=60, ge=1, le=120)


class MathConfig(BaseConfig):
    task: Literal["integral", "identity", "linear_system"]
    expression: str | None = Field(default=None, max_length=256)
    variable: str = Field(default="x", pattern=r"^[a-zA-Z][a-zA-Z0-9]{0,15}$")
    bounds: list[float] | None = Field(default=None, min_length=2, max_length=2)
    left: str | None = Field(default=None, max_length=256)
    right: str | None = Field(default=None, max_length=256)
    matrix: list[list[float]] | None = None
    vector: list[float] | None = None

    @model_validator(mode="after")
    def fields_for_task(self):
        import math

        if self.task == "integral" and not self.expression:
            raise ValueError("integral requires expression")
        if self.bounds and (
            not all(math.isfinite(x) for x in self.bounds) or self.bounds[0] >= self.bounds[1]
        ):
            raise ValueError("bounds must be finite and increasing")
        if self.task == "identity" and (self.left is None or self.right is None):
            raise ValueError("identity requires left and right")
        if self.task == "linear_system":
            n = len(self.matrix or [])
            if not 1 <= n <= 100 or any(len(row) != n for row in self.matrix) or len(self.vector or []) != n:
                raise ValueError("linear_system requires square matrix and vector, size 1..100")
            if not all(math.isfinite(x) for row in self.matrix for x in row) or not all(
                math.isfinite(x) for x in self.vector
            ):
                raise ValueError("matrix and vector must be finite")
        return self


class MLConfig(BaseConfig):
    dataset: str = Field(min_length=1, max_length=4096)
    task: Literal["regression", "classification"] = "regression"
    target: str = Field(min_length=1, max_length=200)
    features: list[str] = Field(min_length=1, max_length=50)
    row_id: str | None = None
    split: Literal["chronological", "grouped", "random"] = "chronological"
    timestamp: str | None = None
    group: str | None = None
    feature_availability: dict[str, Literal["at_prediction", "after_outcome", "unknown"]]
    feature_timestamps: dict[str, str] = Field(default_factory=dict)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    alphas: list[float] = Field(default_factory=lambda: [0.01, 1.0, 100.0], min_length=1, max_length=10)
    gap_rows: int = Field(default=0, ge=0, le=1000)

    @model_validator(mode="after")
    def validate_leakage_contract(self):
        import math

        if len(set(self.features)) != len(self.features):
            raise ValueError("features must be unique")
        if self.target in self.features:
            raise ValueError("target leakage: target cannot be an input feature")
        if set(self.feature_availability) != set(self.features) or any(
            value != "at_prediction" for value in self.feature_availability.values()
        ):
            raise ValueError(
                "feature availability must declare every feature at_prediction; unknown/post-outcome features are leakage risks"
            )
        if not set(self.feature_timestamps).issubset(self.features):
            raise ValueError("feature_timestamps contains an unknown feature")
        if (self.split == "chronological" or self.feature_timestamps) and not self.timestamp:
            raise ValueError("chronological split and feature timestamp checks require timestamp")
        if self.split == "grouped" and not self.group:
            raise ValueError("grouped split requires group column")
        if self.split != "chronological" and self.gap_rows:
            raise ValueError("gap_rows applies only to chronological split")
        if any(not math.isfinite(x) or not 0 < x <= 1e6 for x in self.alphas):
            raise ValueError("alphas must be finite, positive and <= 1e6")
        return self


class FinanceConfig(BaseConfig):
    dataset: str = Field(min_length=1, max_length=4096)
    strategy: Literal["momentum", "moving_average"] = "momentum"
    lookback: int = Field(default=5, ge=1, le=252)
    initial_cash: float = Field(default=10000.0, gt=0, le=1e12, allow_inf_nan=False)
    fee_bps: float = Field(default=5.0, ge=0, le=1000, allow_inf_nan=False)
    slippage_bps: float = Field(default=5.0, ge=0, le=1000, allow_inf_nan=False)
    heldout_start: str = Field(min_length=1, max_length=40)
    annualization: int = Field(default=252, ge=1, le=366)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    price_basis: Literal["raw_no_corporate_actions", "consistent_adjusted_ohlc"] = "raw_no_corporate_actions"
    variant_id: str = Field(default="fixed-v1", max_length=100)
