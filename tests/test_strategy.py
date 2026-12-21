import numpy as np
import pandas as pd

from bourse_prediction.strategy import (
    TrendStrategyConfig,
    add_trend_features,
    trend_backtest,
)


def trending_data():
    rows = 260
    dates = pd.bdate_range("2020-01-02", periods=rows)
    frames = []
    for ticker, close in [
        ("AAA", 100 * np.exp(np.linspace(0, 0.7, rows))),
        ("BBB", np.linspace(100, 90, rows)),
    ]:
        frames.append(
            pd.DataFrame(
                {
                    "Date": dates,
                    "ticker": ticker,
                    "Open": close * 0.995,
                    "High": close * 1.01,
                    "Low": close * 0.99,
                    "Close": close,
                    "Volume": 1_000_000,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "Date"])


def test_trend_features_are_computed():
    featured = add_trend_features(trending_data())
    assert {
        "sma_50",
        "sma_200",
        "momentum_20",
        "atr_14",
        "relative_strength_20",
    }.issubset(featured.columns)


def test_trend_backtest_executes_at_next_open():
    config = TrendStrategyConfig(
        risk_fraction=0.01,
        fee_rate=0.0,
        slippage_rate=0.0,
        min_price=0.0,
        min_avg_dollar_volume=0.0,
    )
    daily, trades, summary = trend_backtest(
        trending_data(),
        initial_capital=1000,
        config=config,
    )
    assert summary["strategy"] == "trend_atr"
    assert summary["trades"] >= 1
    assert not trades.empty
    assert (trades["entry_date"] > trades["signal_date"]).all()
    assert summary["final_value"] > 0
    assert len(daily) > 0
    assert (daily["invested"] <= 700).all()
