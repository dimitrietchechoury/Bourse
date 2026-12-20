import json
from pathlib import Path

import numpy as np
import pandas as pd

from bourse_prediction.model import DEFAULT_CONFIDENCE_THRESHOLD, nested_walk_forward_predictions

MODES = {"long", "long-short"}


def backtest_virtual_portfolio(
    predictions: pd.DataFrame,
    initial_capital: float = 1000.0,
    mode: str = "long-short",
) -> tuple[pd.DataFrame, dict]:
    if initial_capital <= 0:
        raise ValueError("Le capital initial doit etre strictement positif")
    if mode not in MODES:
        raise ValueError(f"Le mode doit etre l'un de : {', '.join(sorted(MODES))}")
    required = {"Date", "ticker", "signal", "next_return"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Colonnes de backtest manquantes : {', '.join(sorted(missing))}")
    if predictions.empty:
        raise ValueError("Aucune prediction a backtester")

    data = predictions.sort_values(["Date", "ticker"]).copy()
    portfolio_value = float(initial_capital)
    benchmark_value = float(initial_capital)
    daily_records = []

    for date, group in data.groupby("Date", sort=True):
        starting_value = portfolio_value
        benchmark_return = group["next_return"].mean()
        if pd.notna(benchmark_return):
            benchmark_value *= 1 + float(benchmark_return)

        if mode == "long":
            active = group[group["signal"] == "hausse"].copy()
            active["direction"] = 1.0
        else:
            active = group[group["signal"].isin(["hausse", "baisse"])].copy()
            active["direction"] = np.where(active["signal"] == "hausse", 1.0, -1.0)

        if active.empty or starting_value <= 0:
            positions = 0
            notional = 0.0
            pnl = 0.0
        else:
            positions = int(len(active))
            allocation = starting_value / positions
            notional = allocation * positions
            pnl = float((allocation * active["direction"] * active["next_return"]).sum())
            portfolio_value += pnl

        daily_records.append(
            {
                "Date": pd.Timestamp(date).date().isoformat(),
                "positions": positions,
                "notional": float(notional),
                "pnl": pnl,
                "portfolio_value": float(portfolio_value),
                "benchmark_value": float(benchmark_value),
            }
        )

    daily = pd.DataFrame(daily_records)
    values = daily["portfolio_value"].to_numpy(dtype=float)
    peaks = np.maximum.accumulate(np.concatenate(([initial_capital], values)))[1:]
    daily["drawdown"] = values / peaks - 1
    summary = {
        "initial_capital": float(initial_capital),
        "final_value": float(portfolio_value),
        "total_return": float(portfolio_value / initial_capital - 1),
        "max_drawdown": float(daily["drawdown"].min()),
        "benchmark_final_value": float(benchmark_value),
        "benchmark_total_return": float(benchmark_value / initial_capital - 1),
        "mode": mode,
        "total_days": int(len(daily)),
        "trading_days": int((daily["positions"] > 0).sum()),
        "positions": int(daily["positions"].sum()),
    }
    return daily, summary


def run_backtest(
    data: pd.DataFrame,
    initial_capital: float = 1000.0,
    mode: str = "long-short",
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
    model_names: list[str] | None = None,
    inner_splits: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    predictions = nested_walk_forward_predictions(
        data,
        threshold=threshold,
        n_splits=n_splits,
        model_names=model_names,
        inner_splits=inner_splits,
    )
    daily, summary = backtest_virtual_portfolio(
        predictions,
        initial_capital=initial_capital,
        mode=mode,
    )
    return predictions, daily, summary


def save_backtest(
    output_dir: str | Path,
    predictions: pd.DataFrame,
    daily: pd.DataFrame,
    summary: dict,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "signals.csv", index=False)
    daily.to_csv(output / "daily.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
