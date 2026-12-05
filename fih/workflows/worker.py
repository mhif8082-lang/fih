"""Private isolated computation entry point; serialized input, bounded CPU and threads."""

import json
import sys


def main():
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024, 64 * 1024 * 1024))
        payload = json.load(sys.stdin)
        if payload["kind"] == "math":
            from .mathematics import calculate

            result = calculate(payload["config"])
        elif payload["kind"] == "ml":
            from .machine_learning import experiment

            result = experiment(payload["config"], payload["rows"])
        elif payload["kind"] == "finance":
            from .finance import backtest

            result = backtest(payload["config"], payload["rows"])
        else:
            raise ValueError("Unknown workflow")
        print(json.dumps(result, allow_nan=False))
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
