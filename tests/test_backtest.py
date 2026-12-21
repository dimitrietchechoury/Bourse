import pandas as pd
import pytest

from bourse_prediction.backtest import (
    backtest_positions,
    backtest_virtual_portfolio,
    run_backtest,
)


def sample_predictions():
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
            "ticker": ["AAA", "BBB", "AAA"],
            "signal": ["hausse", "baisse", "neutre"],
            "next_return": [0.10, -0.20, 0.50],
        }
    )


def test_long_short_virtual_portfolio():
    daily, summary = backtest_virtual_portfolio(
        sample_predictions(),
        initial_capital=1000,
        mode="long-short",
    )
    assert summary["final_value"] == pytest.approx(1150)
    assert summary["total_return"] == pytest.approx(0.15)
    assert summary["benchmark_final_value"] == pytest.approx(1425)
    assert summary["positions"] == 2
    assert summary["trading_days"] == 1
    assert daily["portfolio_value"].iloc[-1] == pytest.approx(1150)


def test_long_only_ignores_down_signals():
    _, summary = backtest_virtual_portfolio(
        sample_predictions(),
        initial_capital=1000,
        mode="long",
    )
    assert summary["final_value"] == pytest.approx(1100)
    assert summary["positions"] == 1


def test_run_backtest_with_market_data(market_data):
    predictions, daily, summary = run_backtest(
        market_data,
        initial_capital=1000,
        mode="long-short",
        n_splits=3,
        model_names=["logistic_regression"],
    )
    assert summary["initial_capital"] == 1000
    assert len(daily) > 0
    assert set(predictions["signal"]).issubset({"hausse", "neutre"})
    confident = predictions[predictions["signal"] == "hausse"]
    assert (confident["probability_up"] > 0.70).all()
    assert (confident["expected_return"] > 0.0175).all()


def position_market_data(closes):
    dates = pd.bdate_range("2024-01-01", periods=len(closes))
    close = pd.Series(closes, dtype=float)
    return pd.DataFrame(
        {
            "Date": dates,
            "ticker": "AAA",
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": 1000,
        }
    )


def position_prediction(date):
    return pd.DataFrame(
        {
            "Date": [date],
            "ticker": ["AAA"],
            "signal": ["hausse"],
            "next_return": [0.0],
        }
    )


def test_position_backtest_exits_after_five_sessions():
    market = position_market_data(list(range(100, 120)))
    dates = market["Date"].drop_duplicates().reset_index(drop=True)
    _, trades, summary = backtest_positions(
        position_prediction(dates.iloc[14]),
        market,
        horizon_sessions=5,
        take_profit_return=None,
        stop_loss_return=None,
        fee_rate=0,
        slippage_rate=0,
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "horizon"
    assert trade["exit_date"] == dates.iloc[19].date().isoformat()
    assert trade["holding_sessions"] == 5
    assert summary["horizon_sessions"] == 5


def test_position_backtest_exits_at_atr_trailing_stop():
    closes = [100] * 14 + [110, 111, 112, 100, 99, 98, 97, 96, 95, 94]
    market = position_market_data(closes)
    dates = market["Date"].drop_duplicates().reset_index(drop=True)
    _, trades, _ = backtest_positions(
        position_prediction(dates.iloc[14]),
        market,
        horizon_sessions=5,
        atr_multiple=0.1,
        take_profit_return=None,
        stop_loss_return=None,
        fee_rate=0,
        slippage_rate=0,
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "atr_stop"
    assert trade["holding_sessions"] == 1


def test_position_backtest_takes_profit_at_one_point_five_percent():
    closes = [100] * 15 + [103, 104]
    market = position_market_data(closes)
    dates = market["Date"].drop_duplicates().reset_index(drop=True)
    _, trades, summary = backtest_positions(
        position_prediction(dates.iloc[14]),
        market,
        horizon_sessions=5,
        take_profit_return=0.015,
        fee_rate=0,
        slippage_rate=0,
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "take_profit"
    assert trade["exit_date"] == dates.iloc[15].date().isoformat()
    assert trade["exit_price"] == pytest.approx(101.5)
    assert trade["holding_sessions"] == 1
    assert summary["take_profit_return"] == 0.015


def test_position_backtest_stops_loss_at_two_percent():
    closes = [100] * 15 + [98, 97]
    market = position_market_data(closes)
    dates = market["Date"].drop_duplicates().reset_index(drop=True)
    _, trades, summary = backtest_positions(
        position_prediction(dates.iloc[14]),
        market,
        horizon_sessions=5,
        atr_multiple=5.0,
        take_profit_return=0.015,
        stop_loss_return=0.02,
        fee_rate=0,
        slippage_rate=0,
    )
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "stop_loss"
    assert trade["exit_date"] == dates.iloc[15].date().isoformat()
    assert trade["exit_price"] == pytest.approx(98)
    assert trade["holding_sessions"] == 1
    assert summary["stop_loss_return"] == 0.02
