import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def market_data():
    rng = np.random.default_rng(42)
    rows = 320
    dates = pd.bdate_range("2021-01-04", periods=rows)
    frames = []
    for ticker_index, ticker in enumerate(["AAA", "BBB"]):
        trend = 0.0004 if ticker_index == 0 else -0.0002
        returns = rng.normal(trend, 0.018, rows)
        close = 100 * np.exp(np.cumsum(returns))
        open_prices = close * (1 + rng.normal(0, 0.004, rows))
        high = np.maximum(open_prices, close) * (1 + rng.random(rows) * 0.008)
        low = np.minimum(open_prices, close) * (1 - rng.random(rows) * 0.008)
        volume = rng.integers(1_000, 20_000, rows).astype(float)
        frames.append(
            pd.DataFrame(
                {
                    "Date": dates,
                    "ticker": ticker,
                    "Open": open_prices,
                    "High": high,
                    "Low": low,
                    "Close": close,
                    "Volume": volume,
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "Date"]).reset_index(drop=True)
