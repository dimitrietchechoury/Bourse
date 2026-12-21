import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class TrendStrategyConfig:
    risk_fraction: float = 0.005
    max_position_fraction: float = 0.20
    max_invested_fraction: float = 0.60
    atr_multiple: float = 2.0
    fee_rate: float = 0.001
    slippage_rate: float = 0.001
    min_price: float = 5.0
    min_avg_dollar_volume: float = 20_000_000.0


def _rolling_mean(data: pd.DataFrame, column: str, window: int) -> pd.Series:
    return data.groupby("ticker", sort=False)[column].transform(
        lambda values: values.rolling(window=window, min_periods=window).mean()
    )


def add_trend_features(data: pd.DataFrame) -> pd.DataFrame:
    required = {"Date", "ticker", "Open", "High", "Low", "Close", "Volume"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Colonnes obligatoires manquantes : {', '.join(sorted(missing))}")

    featured = data.copy()
    featured["Date"] = pd.to_datetime(featured["Date"])
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        featured[column] = pd.to_numeric(featured[column], errors="coerce")
    featured = featured.sort_values(["ticker", "Date"]).reset_index(drop=True)
    grouped = featured.groupby("ticker", sort=False)

    featured["sma_50"] = _rolling_mean(featured, "Close", 50)
    featured["sma_200"] = _rolling_mean(featured, "Close", 200)
    featured["momentum_20"] = grouped["Close"].transform(
        lambda values: values.pct_change(periods=20, fill_method=None)
    )
    featured["avg_volume_20"] = _rolling_mean(featured, "Volume", 20)
    featured["avg_dollar_volume_20"] = featured["avg_volume_20"] * featured["Close"]

    previous_close = grouped["Close"].shift(1)
    true_range = pd.concat(
        [
            featured["High"] - featured["Low"],
            (featured["High"] - previous_close).abs(),
            (featured["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    featured["atr_14"] = true_range.groupby(featured["ticker"], sort=False).transform(
        lambda values: values.rolling(window=14, min_periods=14).mean()
    )

    featured["_daily_return"] = grouped["Close"].transform(
        lambda values: values.pct_change(fill_method=None)
    )
    benchmark_returns = featured.groupby("Date")["_daily_return"].mean().sort_index()
    benchmark_cumulative = (1 + benchmark_returns).cumprod()
    benchmark_momentum = benchmark_cumulative.pct_change(periods=20, fill_method=None)
    featured["relative_strength_20"] = featured["momentum_20"] - featured["Date"].map(
        benchmark_momentum
    )
    return featured.drop(columns=["_daily_return"])


def _validate_config(config: TrendStrategyConfig) -> None:
    if not 0 < config.risk_fraction <= 1:
        raise ValueError("risk_fraction doit etre dans ]0, 1]")
    if not 0 < config.max_position_fraction <= 1:
        raise ValueError("max_position_fraction doit etre dans ]0, 1]")
    if not 0 < config.max_invested_fraction <= 1:
        raise ValueError("max_invested_fraction doit etre dans ]0, 1]")
    if config.atr_multiple <= 0:
        raise ValueError("atr_multiple doit etre strictement positif")
    if config.fee_rate < 0 or config.slippage_rate < 0:
        raise ValueError("Les frais et le slippage ne peuvent pas etre negatifs")
    if config.min_price < 0 or config.min_avg_dollar_volume < 0:
        raise ValueError("Les seuils de liquidite ne peuvent pas etre negatifs")


def trend_backtest(
    data: pd.DataFrame,
    initial_capital: float = 1000.0,
    config: TrendStrategyConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if initial_capital <= 0:
        raise ValueError("Le capital initial doit etre strictement positif")
    config = config or TrendStrategyConfig()
    _validate_config(config)

    featured = add_trend_features(data)
    featured["entry_signal"] = (
        featured["Close"].gt(featured["sma_200"])
        & featured["sma_50"].gt(featured["sma_200"])
        & featured["momentum_20"].gt(0)
        & featured["relative_strength_20"].gt(0)
        & featured["Close"].ge(config.min_price)
        & featured["avg_dollar_volume_20"].ge(config.min_avg_dollar_volume)
        & featured["atr_14"].notna()
    ).fillna(False)

    first_close = featured.groupby("ticker")["Close"].first().to_dict()
    last_close = {}
    positions = {}
    pending_entries = {}
    pending_exits = set()
    trades = []
    daily_records = []
    cash = float(initial_capital)

    def execute_exit(ticker: str, raw_exit_price: float, date, reason: str) -> None:
        nonlocal cash
        position = positions.pop(ticker)
        exit_price = raw_exit_price * (1 - config.slippage_rate)
        gross = position["shares"] * exit_price
        fee = gross * config.fee_rate
        cash += gross - fee
        cost_basis = position["entry_notional"] + position["entry_fee"]
        pnl = gross - fee - cost_basis
        trades.append(
            {
                "ticker": ticker,
                "signal_date": position["signal_date"].date().isoformat(),
                "entry_date": position["entry_date"].date().isoformat(),
                "exit_date": pd.Timestamp(date).date().isoformat(),
                "entry_price": position["entry_price"],
                "exit_price": exit_price,
                "shares": position["shares"],
                "pnl": pnl,
                "return": pnl / cost_basis if cost_basis else 0.0,
                "fees": position["entry_fee"] + fee,
                "exit_reason": reason,
            }
        )

    def execute_entry(
        ticker: str,
        stop_distance: float,
        signal_date,
        date,
        open_price: float,
        open_prices: dict,
    ) -> None:
        nonlocal cash
        if ticker in positions or stop_distance <= 0:
            return
        execution_price = open_price * (1 + config.slippage_rate)
        current_invested = sum(
            position["shares"] * open_prices.get(name, position["entry_price"])
            for name, position in positions.items()
        )
        portfolio_value = cash + current_invested
        if portfolio_value <= 0:
            return
        available_invested = (
            portfolio_value * config.max_invested_fraction - current_invested
        )
        if available_invested <= 0:
            return

        shares_by_risk = portfolio_value * config.risk_fraction / stop_distance
        shares_by_position = (
            portfolio_value * config.max_position_fraction / execution_price
        )
        shares_by_invested = available_invested / execution_price
        shares_by_cash = cash / (execution_price * (1 + config.fee_rate))
        shares = min(
            shares_by_risk,
            shares_by_position,
            shares_by_invested,
            shares_by_cash,
        )
        if shares <= 1e-12:
            return

        gross = shares * execution_price
        fee = gross * config.fee_rate
        cash -= gross + fee
        positions[ticker] = {
            "shares": shares,
            "entry_price": execution_price,
            "entry_notional": gross,
            "entry_fee": fee,
            "stop": max(execution_price - stop_distance, 0.0),
            "highest_close": execution_price,
            "entry_date": pd.Timestamp(date),
            "signal_date": pd.Timestamp(signal_date),
        }

    for date, group in featured.groupby("Date", sort=True):
        open_prices = group.set_index("ticker")["Open"].to_dict()
        close_prices = group.set_index("ticker")["Close"].to_dict()
        exited_today = set()

        for ticker in list(pending_exits):
            if ticker in positions and ticker in open_prices:
                execute_exit(ticker, open_prices[ticker], date, "sma50")
                exited_today.add(ticker)
        pending_exits.clear()

        for ticker, pending in list(pending_entries.items()):
            if (
                ticker not in positions
                and ticker not in exited_today
                and ticker in open_prices
            ):
                execute_entry(
                    ticker,
                    pending["stop_distance"],
                    pending["signal_date"],
                    date,
                    open_prices[ticker],
                    open_prices,
                )
        pending_entries.clear()

        for ticker in list(positions):
            rows = group[group["ticker"] == ticker]
            if rows.empty:
                continue
            row = rows.iloc[0]
            position = positions[ticker]
            if row["Low"] <= position["stop"]:
                execute_exit(ticker, position["stop"], date, "atr_stop")
                exited_today.add(ticker)
                continue
            if row["Close"] < row["sma_50"]:
                pending_exits.add(ticker)
                continue
            position["highest_close"] = max(position["highest_close"], row["Close"])
            new_stop = position["highest_close"] - config.atr_multiple * row["atr_14"]
            position["stop"] = max(position["stop"], new_stop)

        last_close.update(close_prices)

        for _, row in group.iterrows():
            ticker = row["ticker"]
            if (
                row["entry_signal"]
                and ticker not in positions
                and ticker not in pending_exits
                and ticker not in exited_today
            ):
                pending_entries[ticker] = {
                    "stop_distance": config.atr_multiple * row["atr_14"],
                    "signal_date": date,
                }

        invested = sum(
            position["shares"] * last_close.get(name, position["entry_price"])
            for name, position in positions.items()
        )
        benchmark_value = initial_capital * np.mean(
            [
                last_close[ticker] / first_close[ticker]
                for ticker in first_close
                if ticker in last_close
            ]
        )
        daily_records.append(
            {
                "Date": pd.Timestamp(date).date().isoformat(),
                "portfolio_value": float(cash + invested),
                "cash": float(cash),
                "invested": float(invested),
                "positions": len(positions),
                "benchmark_value": float(benchmark_value),
            }
        )

    last_date = featured["Date"].max()
    for ticker in list(positions):
        execute_exit(
            ticker,
            last_close.get(ticker, positions[ticker]["entry_price"]),
            last_date,
            "end_of_data",
        )

    final_value = float(cash)
    final_benchmark = float(
        initial_capital
        * np.mean(
            [
                last_close[ticker] / first_close[ticker]
                for ticker in first_close
                if ticker in last_close
            ]
        )
    )
    if daily_records:
        daily_records[-1].update(
            {
                "portfolio_value": final_value,
                "cash": final_value,
                "invested": 0.0,
                "positions": 0,
                "benchmark_value": final_benchmark,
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
        "strategy": "trend_atr",
        "initial_capital": float(initial_capital),
        "final_value": final_value,
        "total_return": float(final_value / initial_capital - 1),
        "max_drawdown": float(daily["drawdown"].min()),
        "benchmark_final_value": final_benchmark,
        "benchmark_total_return": float(final_benchmark / initial_capital - 1),
        "trades": int(len(trades_frame)),
        "win_rate": win_rate,
        "average_trade_return": average_trade_return,
        "total_fees": total_fees,
        "total_days": int(len(daily)),
        "trading_days": int((daily["positions"] > 0).sum()),
        "config": asdict(config),
    }
    return daily, trades_frame, summary


def save_trend_backtest(
    output_dir: str | Path,
    daily: pd.DataFrame,
    trades: pd.DataFrame,
    summary: dict,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output / "daily.csv", index=False)
    trades.to_csv(output / "trades.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
