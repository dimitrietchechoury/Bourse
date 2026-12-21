import json
from pathlib import Path

import numpy as np
import pandas as pd

from bourse_prediction.data import RAW_COLUMNS
from bourse_prediction.features import (
    DEFAULT_HORIZON_SESSIONS,
    DEFAULT_TARGET_RETURN,
    add_technical_features,
)
from bourse_prediction.model import DEFAULT_CONFIDENCE_THRESHOLD, nested_walk_forward_predictions

MODES = {"long", "long-short"}
DEFAULT_TAKE_PROFIT_RETURN = 0.015
DEFAULT_STOP_LOSS_RETURN = 0.02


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


def backtest_positions(
    predictions: pd.DataFrame,
    market_data: pd.DataFrame,
    initial_capital: float = 1000.0,
    mode: str = "long-short",
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
    atr_multiple: float = 2.0,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.001,
    max_position_fraction: float = 0.20,
    max_invested_fraction: float = 0.60,
    take_profit_return: float | None = DEFAULT_TAKE_PROFIT_RETURN,
    stop_loss_return: float | None = DEFAULT_STOP_LOSS_RETURN,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if initial_capital <= 0:
        raise ValueError("Le capital initial doit etre strictement positif")
    if mode not in MODES:
        raise ValueError(f"Le mode doit etre l'un de : {', '.join(sorted(MODES))}")
    if horizon_sessions < 1:
        raise ValueError("L'horizon doit etre superieur ou egal a une seance")
    if atr_multiple <= 0:
        raise ValueError("Le multiple ATR doit etre strictement positif")
    if fee_rate < 0 or slippage_rate < 0:
        raise ValueError("Les frais et le slippage ne peuvent pas etre negatifs")
    if not 0 < max_position_fraction <= 1:
        raise ValueError("max_position_fraction doit etre dans ]0, 1]")
    if not 0 < max_invested_fraction <= 1:
        raise ValueError("max_invested_fraction doit etre dans ]0, 1]")
    if take_profit_return is not None and not 0 <= take_profit_return < 1:
        raise ValueError("take_profit_return doit etre dans [0, 1[ ou etre None")
    if stop_loss_return is not None and not 0 <= stop_loss_return < 1:
        raise ValueError("stop_loss_return doit etre dans [0, 1[ ou etre None")

    required_predictions = {"Date", "ticker", "signal"}
    missing = required_predictions.difference(predictions.columns)
    if missing:
        raise ValueError(
            f"Colonnes de prediction manquantes : {', '.join(sorted(missing))}"
        )
    required_market = set(RAW_COLUMNS)
    missing = required_market.difference(market_data.columns)
    if missing:
        raise ValueError(
            f"Colonnes de marche manquantes : {', '.join(sorted(missing))}"
        )
    if predictions.empty or market_data.empty:
        raise ValueError("Aucune prediction ou donnee de marche a backtester")

    signals = predictions.copy()
    signals["Date"] = pd.to_datetime(signals["Date"])
    signals["ticker"] = signals["ticker"].astype(str)
    featured = add_technical_features(
        market_data, horizon_sessions=horizon_sessions, target_return=target_return
    ).sort_values(["ticker", "Date"]).reset_index(drop=True)
    featured["_benchmark_return"] = featured.groupby("ticker", sort=False)[
        "Close"
    ].pct_change(fill_method=None)
    benchmark_returns = featured.groupby("Date")["_benchmark_return"].mean()
    signals_by_date = {
        pd.Timestamp(date): group for date, group in signals.groupby("Date", sort=True)
    }
    date_index = {
        pd.Timestamp(date): index
        for index, date in enumerate(sorted(featured["Date"].unique()))
    }

    cash = float(initial_capital)
    benchmark_value = float(initial_capital)
    positions = {}
    trades = []
    daily_records = []
    last_close = {}

    def current_invested(close_prices: dict) -> float:
        return float(
            sum(
                position["shares"]
                * close_prices.get(ticker, position["last_price"])
                for ticker, position in positions.items()
            )
        )

    def current_portfolio_value(close_prices: dict) -> float:
        value = cash
        for ticker, position in positions.items():
            price = close_prices.get(ticker, position["last_price"])
            if position["direction"] == 1:
                value += position["shares"] * price
            else:
                value -= position["shares"] * price
        return float(value)

    def execute_exit(ticker: str, raw_exit_price: float, date, reason: str) -> None:
        nonlocal cash
        position = positions.pop(ticker)
        direction = position["direction"]
        if direction == 1:
            exit_price = raw_exit_price * (1 - slippage_rate)
            gross = position["shares"] * exit_price
            fee = gross * fee_rate
            cash += gross - fee
            pnl = gross - fee - position["entry_notional"] - position["entry_fee"]
        else:
            exit_price = raw_exit_price * (1 + slippage_rate)
            gross = position["shares"] * exit_price
            fee = gross * fee_rate
            cash -= gross + fee
            pnl = (
                position["entry_notional"]
                - position["entry_fee"]
                - gross
                - fee
            )
        cost_basis = position["entry_notional"] + position["entry_fee"]
        holding_sessions = max(
            date_index[pd.Timestamp(date)] - position["entry_index"], 0
        )
        trades.append(
            {
                "ticker": ticker,
                "direction": "long" if direction == 1 else "short",
                "signal_date": position["signal_date"].date().isoformat(),
                "entry_date": position["entry_date"].date().isoformat(),
                "exit_date": pd.Timestamp(date).date().isoformat(),
                "entry_price": position["entry_price"],
                "exit_price": exit_price,
                "shares": position["shares"],
                "pnl": pnl,
                "return": pnl / cost_basis if cost_basis else 0.0,
                "fees": position["entry_fee"] + fee,
                "holding_sessions": holding_sessions,
                "exit_reason": reason,
            }
        )

    def execute_entry(ticker: str, signal_row, date, row, close_prices: dict) -> None:
        nonlocal cash
        if ticker in positions:
            return
        signal = signal_row["signal"]
        if signal == "hausse":
            direction = 1
        elif signal == "baisse" and mode == "long-short":
            direction = -1
        else:
            return
        atr = float(row["atr_14"])
        if not np.isfinite(atr) or atr <= 0:
            return
        portfolio_value = current_portfolio_value(close_prices)
        invested = current_invested(close_prices)
        available_invested = (
            portfolio_value * max_invested_fraction - invested
        )
        if portfolio_value <= 0 or available_invested <= 0:
            return
        execution_price = float(row["Close"]) * (
            1 + slippage_rate if direction == 1 else 1 - slippage_rate
        )
        if execution_price <= 0:
            return
        allocation = min(
            portfolio_value * max_position_fraction, available_invested
        )
        shares = allocation / execution_price
        if direction == 1:
            shares = min(shares, cash / (execution_price * (1 + fee_rate)))
        if shares <= 1e-12:
            return
        stop_distance = atr_multiple * atr
        gross = shares * execution_price
        fee = gross * fee_rate
        if direction == 1:
            cash -= gross + fee
            stop = max(execution_price - stop_distance, 0.0)
        else:
            cash += gross - fee
            stop = execution_price + stop_distance
        take_profit = None
        if take_profit_return:
            if direction == 1:
                take_profit = execution_price * (1 + take_profit_return)
            else:
                take_profit = execution_price * (1 - take_profit_return)
        stop_loss = None
        if stop_loss_return:
            if direction == 1:
                stop_loss = execution_price * (1 - stop_loss_return)
            else:
                stop_loss = execution_price * (1 + stop_loss_return)
        positions[ticker] = {
            "direction": direction,
            "shares": shares,
            "entry_price": execution_price,
            "entry_notional": gross,
            "entry_fee": fee,
            "stop": stop,
            "take_profit": take_profit,
            "stop_loss": stop_loss,
            "highest_close": execution_price,
            "lowest_close": execution_price,
            "last_price": float(row["Close"]),
            "entry_date": pd.Timestamp(date),
            "signal_date": pd.Timestamp(signal_row["Date"]),
            "entry_index": date_index[pd.Timestamp(date)],
        }

    for date, group in featured.groupby("Date", sort=True):
        date = pd.Timestamp(date)
        rows = group.set_index("ticker", drop=False)
        close_prices = rows["Close"].to_dict()
        last_close.update(close_prices)
        current_index = date_index[date]
        exited_today = set()

        for ticker in list(positions):
            if ticker not in rows.index:
                continue
            row = rows.loc[ticker]
            position = positions[ticker]
            atr = float(row["atr_14"])
            if np.isfinite(atr) and atr > 0:
                if position["direction"] == 1:
                    position["highest_close"] = max(
                        position["highest_close"], float(row["Close"])
                    )
                    new_stop = position["highest_close"] - atr_multiple * atr
                    position["stop"] = max(position["stop"], new_stop)
                else:
                    position["lowest_close"] = min(
                        position["lowest_close"], float(row["Close"])
                    )
                    new_stop = position["lowest_close"] + atr_multiple * atr
                    position["stop"] = min(position["stop"], new_stop)
            atr_stop = float(position["stop"])
            stop_loss = position.get("stop_loss")
            if position["direction"] == 1:
                effective_stop = (
                    atr_stop if stop_loss is None else max(atr_stop, stop_loss)
                )
                stopped = row["Low"] <= effective_stop
                stop_reason = (
                    "stop_loss"
                    if stop_loss is not None and stop_loss >= atr_stop
                    else "atr_stop"
                )
            else:
                effective_stop = (
                    atr_stop if stop_loss is None else min(atr_stop, stop_loss)
                )
                stopped = row["High"] >= effective_stop
                stop_reason = (
                    "stop_loss"
                    if stop_loss is not None and stop_loss <= atr_stop
                    else "atr_stop"
                )
            if stopped:
                execute_exit(ticker, effective_stop, date, stop_reason)
                exited_today.add(ticker)
                continue
            take_profit = position.get("take_profit")
            target_hit = False
            if take_profit is not None:
                if position["direction"] == 1:
                    target_hit = row["High"] >= take_profit
                else:
                    target_hit = row["Low"] <= take_profit
            if target_hit:
                execute_exit(ticker, float(take_profit), date, "take_profit")
                exited_today.add(ticker)
                continue
            if current_index - position["entry_index"] >= horizon_sessions:
                execute_exit(ticker, float(row["Close"]), date, "horizon")
                exited_today.add(ticker)

        signal_group = signals_by_date.get(date)
        if signal_group is not None:
            for _, signal_row in signal_group.sort_values("ticker").iterrows():
                ticker = str(signal_row["ticker"])
                if (
                    ticker not in rows.index
                    or ticker in positions
                    or ticker in exited_today
                ):
                    continue
                execute_entry(
                    ticker, signal_row, date, rows.loc[ticker], close_prices
                )

        benchmark_return = benchmark_returns.get(date, np.nan)
        if pd.notna(benchmark_return):
            benchmark_value *= 1 + float(benchmark_return)
        invested = current_invested(close_prices)
        portfolio_value = current_portfolio_value(close_prices)
        daily_records.append(
            {
                "Date": date.date().isoformat(),
                "portfolio_value": float(portfolio_value),
                "cash": float(cash),
                "invested": float(invested),
                "positions": len(positions),
                "benchmark_value": float(benchmark_value),
            }
        )

    last_date = pd.Timestamp(featured["Date"].max())
    for ticker in list(positions):
        position = positions[ticker]
        execute_exit(
            ticker,
            last_close.get(ticker, position["last_price"]),
            last_date,
            "end_of_data",
        )
    final_value = float(cash)
    if daily_records:
        daily_records[-1].update(
            {
                "portfolio_value": final_value,
                "cash": final_value,
                "invested": 0.0,
                "positions": 0,
                "benchmark_value": float(benchmark_value),
            }
        )

    daily = pd.DataFrame(daily_records)
    values = daily["portfolio_value"].to_numpy(dtype=float)
    peaks = np.maximum.accumulate(np.concatenate(([initial_capital], values)))[1:]
    daily["drawdown"] = values / peaks - 1
    trades_frame = pd.DataFrame(trades)
    if trades_frame.empty:
        win_rate = None
        average_trade_return = None
        total_fees = 0.0
    else:
        win_rate = float((trades_frame["pnl"] > 0).mean())
        average_trade_return = float(trades_frame["return"].mean())
        total_fees = float(trades_frame["fees"].sum())

    summary = {
        "strategy": "ml_atr",
        "initial_capital": float(initial_capital),
        "final_value": final_value,
        "total_return": float(final_value / initial_capital - 1),
        "max_drawdown": float(daily["drawdown"].min()),
        "benchmark_final_value": float(benchmark_value),
        "benchmark_total_return": float(benchmark_value / initial_capital - 1),
        "mode": mode,
        "horizon_sessions": horizon_sessions,
        "target_return": target_return,
        "take_profit_return": take_profit_return,
        "stop_loss_return": stop_loss_return,
        "atr_multiple": atr_multiple,
        "trades": int(len(trades_frame)),
        "positions": int(len(trades_frame)),
        "win_rate": win_rate,
        "average_trade_return": average_trade_return,
        "total_fees": total_fees,
        "total_days": int(len(daily)),
        "trading_days": int((daily["positions"] > 0).sum()),
    }
    return daily, trades_frame, summary


def run_backtest(
    data: pd.DataFrame,
    initial_capital: float = 1000.0,
    mode: str = "long-short",
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
    model_names: list[str] | None = None,
    inner_splits: int = 3,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
    atr_multiple: float = 2.0,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.001,
    max_position_fraction: float = 0.20,
    max_invested_fraction: float = 0.60,
    return_trades: bool = False,
    take_profit_return: float | None = DEFAULT_TAKE_PROFIT_RETURN,
    stop_loss_return: float | None = DEFAULT_STOP_LOSS_RETURN,
) -> tuple:
    predictions = nested_walk_forward_predictions(
        data,
        threshold=threshold,
        n_splits=n_splits,
        model_names=model_names,
        inner_splits=inner_splits,
        horizon_sessions=horizon_sessions,
        target_return=target_return,
    )
    daily, trades, summary = backtest_positions(
        predictions,
        data,
        initial_capital=initial_capital,
        mode=mode,
        horizon_sessions=horizon_sessions,
        target_return=target_return,
        atr_multiple=atr_multiple,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        max_position_fraction=max_position_fraction,
        max_invested_fraction=max_invested_fraction,
        take_profit_return=take_profit_return,
        stop_loss_return=stop_loss_return,
    )
    if return_trades:
        return predictions, daily, trades, summary
    return predictions, daily, summary


def save_backtest(
    output_dir: str | Path,
    predictions: pd.DataFrame,
    daily: pd.DataFrame,
    summary: dict,
    trades: pd.DataFrame | None = None,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / "signals.csv", index=False)
    daily.to_csv(output / "daily.csv", index=False)
    if trades is not None:
        trades.to_csv(output / "trades.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
