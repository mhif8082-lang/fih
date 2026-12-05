"""Offline, bounded, reproducible scientific workflows. No model or network calls."""

from .runner import run_backtest, run_math, run_ml

__all__ = ["run_math", "run_ml", "run_backtest"]
