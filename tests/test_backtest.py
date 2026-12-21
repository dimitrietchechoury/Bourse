import pandas as pd
import pytest

from bourse_prediction.backtest import backtest_virtual_portfolio, run_backtest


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
    assert set(predictions["signal"]).issubset({"hausse", "baisse", "neutre"})
