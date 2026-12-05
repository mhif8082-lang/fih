from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone


def _date(text):
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()
    except (ValueError, AttributeError) as exc:
        raise ValueError("date must be ISO 8601; timezone-naive values are treated as UTC") from exc


def _metrics(curve, starting_equity, annualization):
    values = [starting_equity] + [point["equity"] for point in curve]
    returns = [values[i] / values[i - 1] - 1 for i in range(1, len(values))]
    peak, drawdown = starting_equity, 0.0
    for value in values:
        peak = max(peak, value)
        drawdown = min(drawdown, value / peak - 1)
    volatility = statistics.stdev(returns) * math.sqrt(annualization) if len(returns) > 1 else None
    ratio = values[-1] / starting_equity
    exponent = math.log(ratio) * annualization / max(1, len(curve)) if ratio > 0 else float("-inf")
    annualized = math.expm1(exponent) if -700 < exponent < 700 else None
    return {
        "start_date": curve[0]["date"],
        "end_date": curve[-1]["date"],
        "observations": len(curve),
        "starting_equity": starting_equity,
        "ending_equity": values[-1],
        "total_return": ratio - 1,
        "annualized_return": annualized,
        "annualized_volatility": volatility,
        "sharpe_zero_cash_rate": (
            statistics.mean(returns) * annualization / volatility if volatility else None
        ),
        "maximum_drawdown": drawdown,
        "worst_period_return": min(returns),
        "exposure_fraction": sum(point["shares"] > 0 for point in curve) / len(curve),
        "leverage_maximum": max(point["shares"] * point["close"] / point["equity"] for point in curve),
        "trade_count": sum(point["trades"] for point in curve),
        "fees": sum(point["fees"] for point in curve),
        "slippage_cost": sum(point["slippage_cost"] for point in curve),
        "gross_turnover_per_starting_equity": sum(point["traded_notional"] for point in curve)
        / starting_equity,
    }


def _simulate(config, rows, *, baseline=False, cost_multiplier=1, delay=1):
    cash, shares = config["initial_cash"], 0.0
    fee, slip = config["fee_bps"] / 10000 * cost_multiplier, config["slippage_bps"] / 10000 * cost_multiplier
    closes = [row["close"] for row in rows]
    signals = []
    for i, price in enumerate(closes):
        if i < config["lookback"]:
            signals.append(False)
        elif config["strategy"] == "momentum":
            signals.append(price > closes[i - config["lookback"]])
        else:
            signals.append(price > statistics.mean(closes[i - config["lookback"] + 1 : i + 1]))
    curve, trades = [], []
    for i, row in enumerate(rows):
        wanted = True if baseline else (signals[i - delay] if i >= delay else False)
        fees, slip_cost, notional, count = 0.0, 0.0, 0.0, 0
        direction, quantity, price = None, 0.0, 0.0
        if wanted and shares == 0:
            price = row["open"] * (1 + slip)
            quantity = cash / (price * (1 + fee))
            notional = quantity * price
            fees = notional * fee
            slip_cost = quantity * (price - row["open"])
            cash = max(0.0, cash - notional - fees)
            shares = quantity
            direction = "buy"
        elif not wanted and shares > 0:
            price, quantity = row["open"] * (1 - slip), shares
            notional = quantity * price
            fees = notional * fee
            slip_cost = quantity * (row["open"] - price)
            cash += notional - fees
            shares = 0.0
            direction = "sell"
        if direction:
            count = 1
            trades.append(
                {
                    "date": row["date"],
                    "signal_date": (
                        rows[i - delay]["date"]
                        if not baseline and i >= delay
                        else "predetermined buy-and-hold"
                    ),
                    "side": direction,
                    "shares": quantity,
                    "reference_open": row["open"],
                    "fill_price": price,
                    "fee": fees,
                    "slippage_cost": slip_cost,
                }
            )
        curve.append(
            {
                "date": row["date"],
                "open": row["open"],
                "close": row["close"],
                "cash": cash,
                "shares": shares,
                "equity": cash + shares * row["close"],
                "trades": count,
                "fees": fees,
                "slippage_cost": slip_cost,
                "traded_notional": notional,
            }
        )
    return curve, trades


def backtest(config, raw_rows):
    if not raw_rows or not {"date", "open", "close"}.issubset(raw_rows[0]):
        raise ValueError("Finance CSV requires date, open and close columns")
    times = [_date(row["date"]) for row in raw_rows]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Dates must be strictly chronological and unique; input is not silently reordered")
    rows = []
    for row in raw_rows:
        try:
            open_, close = float(row["open"]), float(row["close"])
        except ValueError as exc:
            raise ValueError("Prices must be numeric") from exc
        if not all(math.isfinite(x) and 0 < x <= 1e12 for x in [open_, close]):
            raise ValueError("Prices must be finite and positive, <= 1e12")
        rows.append({"date": row["date"], "open": open_, "close": close})
    if len(rows) < 6:
        raise ValueError("At least six observations are required")
    heldout_time = _date(config["heldout_start"])
    if heldout_time not in times:
        raise ValueError("heldout_start must equal an observed date/time")
    split = times.index(heldout_time)
    if split < 2 or split > len(rows) - 2:
        raise ValueError("Held-out period and pre-heldout period each require at least two observations")
    if config["lookback"] >= split:
        raise ValueError("lookback must fit before heldout_start")
    curve, trades = _simulate(config, rows)
    baseline_curve, baseline_trades = _simulate(config, rows, baseline=True)
    annualization = config["annualization"]
    full = _metrics(curve, config["initial_cash"], annualization)
    heldout = _metrics(curve[split:], curve[split - 1]["equity"], annualization)
    baseline = _metrics(baseline_curve, config["initial_cash"], annualization)
    baseline_heldout = _metrics(baseline_curve[split:], baseline_curve[split - 1]["equity"], annualization)
    stressed, _ = _simulate(config, rows, cost_multiplier=2)
    delayed, _ = _simulate(config, rows, delay=2)
    equity_rows = [
        {
            **point,
            "period": "heldout" if i >= split else "preheldout",
            "baseline_equity": baseline_curve[i]["equity"],
        }
        for i, point in enumerate(curve)
    ]
    result = {
        "full": full,
        "heldout": heldout,
        "baseline": baseline,
        "baseline_heldout": baseline_heldout,
        "trades": trades,
        "baseline_trades": baseline_trades,
        "stress": {
            "double_costs": _metrics(stressed, config["initial_cash"], annualization),
            "one_extra_bar_delay": _metrics(delayed, config["initial_cash"], annualization),
        },
        "heldout_carry_in": {
            "cash": curve[split - 1]["cash"],
            "shares": curve[split - 1]["shares"],
            "marked_equity": curve[split - 1]["equity"],
        },
        "execution": {
            "signal": "At close t using only close observations through t.",
            "fill": "Next observed open t+1, with adverse fractional slippage; commission on filled notional.",
            "position": "Long/cash only, fractional shares, no leverage, no shorting, no borrowing, no cash interest.",
            "baseline": "Predetermined buy-and-hold at first observed open, same costs. Heldout returns include positions carried from prior close.",
            "final_valuation": "Marked at final close; open positions are not silently liquidated and hypothetical exit costs are not charged.",
            "selection": "One prespecified strategy configuration; no parameter tuning. Declared chronological heldout partition is reported separately.",
        },
    }
    limitations = [
        "Research simulation only; no broker, order routing or live data.",
        "Synthetic prices demonstrate timing/accounting behavior and do not establish an investment edge.",
        "Next-open fills assume liquidity and fractional shares; no spread beyond configured slippage, volume limits, market impact, taxes, financing, dividends or corporate-action processing.",
        f"Price basis asserted by user: {config['price_basis']}. Adjusted closes mixed with raw opens are invalid; the application cannot infer provider adjustment history.",
        "Annualization assumes equally spaced observations at the configured periods/year; dates are validated but exchange calendars are not inferred.",
        "A single instrument/fixed parameter backtest has selection, sample and regime limits. Repeated manual strategy variants can contaminate the stated heldout period; variant_id and hashes preserve provenance, not statistical independence.",
        "Heldout starts from previous-close marked equity and may carry existing positions. Pre-heldout bars are warmup/evaluation data, not a model training stage.",
    ]
    return {
        "results": result,
        "tables": {"equity": equity_rows, "trades": trades},
        "limitations": limitations,
    }
