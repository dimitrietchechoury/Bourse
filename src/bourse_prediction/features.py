import numpy as np
import pandas as pd

from bourse_prediction.data import validate_market_data

DEFAULT_HORIZON_SESSIONS = 1
DEFAULT_TARGET_RETURN = 0.0175

FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_21d",
    "volatility_5d",
    "volatility_21d",
    "close_sma_5_ratio",
    "close_sma_10_ratio",
    "close_sma_20_ratio",
    "close_sma_50_ratio",
    "macd_ratio",
    "rsi_14",
    "bollinger_width_20",
    "bollinger_position_20",
    "high_low_range",
    "close_location",
    "open_close_gap",
    "volume_change_5d",
    "volume_sma_20_ratio",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "historical_up_probability_21d",
]

NEWS_CATEGORIES = ["finance", "economie", "politique"]

NEWS_FEATURE_COLUMNS = [
    "news_count_1d",
    "news_count_5d",
    "news_count_21d",
    "news_sentiment_1d",
    "news_sentiment_5d",
    "news_sentiment_21d",
] + [f"news_count_{category}_5d" for category in NEWS_CATEGORIES] + [
    f"news_sentiment_{category}_5d" for category in NEWS_CATEGORIES
]


def _rolling_mean(data: pd.DataFrame, column: str, window: int) -> pd.Series:
    return data.groupby("ticker", sort=False)[column].transform(
        lambda values: values.rolling(window=window, min_periods=window).mean()
    )


def _rolling_std(data: pd.DataFrame, column: str, window: int) -> pd.Series:
    return data.groupby("ticker", sort=False)[column].transform(
        lambda values: values.rolling(window=window, min_periods=window).std()
    )


def _ewm_mean(data: pd.DataFrame, column: str, span: int) -> pd.Series:
    return data.groupby("ticker", sort=False)[column].transform(
        lambda values: values.ewm(span=span, adjust=False, min_periods=span).mean()
    )


def _pct_change(data: pd.DataFrame, column: str, periods: int) -> pd.Series:
    return data.groupby("ticker", sort=False)[column].transform(
        lambda values: values.pct_change(periods=periods, fill_method=None)
    )


def _diff(data: pd.DataFrame, column: str, periods: int = 1) -> pd.Series:
    return data.groupby("ticker", sort=False)[column].transform(
        lambda values: values.diff(periods=periods)
    )


def add_technical_features(
    data: pd.DataFrame,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> pd.DataFrame:
    if horizon_sessions < 1:
        raise ValueError("L'horizon doit etre superieur ou egal a une seance")
    if target_return < 0:
        raise ValueError("Le rendement cible doit etre positif ou nul")
    validate_market_data(data)
    featured = data.copy()
    featured["Date"] = pd.to_datetime(featured["Date"])
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        featured[column] = pd.to_numeric(featured[column], errors="coerce")
    featured = featured.sort_values(["ticker", "Date"]).reset_index(drop=True)

    for periods in [1, 5, 10, 21]:
        featured[f"return_{periods}d"] = _pct_change(featured, "Close", periods)

    featured["volatility_5d"] = _rolling_std(featured, "return_1d", 5)
    featured["volatility_21d"] = _rolling_std(featured, "return_1d", 21)

    close = featured["Close"]
    for window in [5, 10, 20, 50]:
        average = _rolling_mean(featured, "Close", window)
        featured[f"close_sma_{window}_ratio"] = close / average - 1

    ema_12 = _ewm_mean(featured, "Close", 12)
    ema_26 = _ewm_mean(featured, "Close", 26)
    featured["macd_ratio"] = (ema_12 - ema_26) / close

    delta = _diff(featured, "Close")
    featured["_gain"] = delta.clip(lower=0)
    featured["_loss"] = -delta.clip(upper=0)
    average_gain = _rolling_mean(featured, "_gain", 14)
    average_loss = _rolling_mean(featured, "_loss", 14)
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + relative_strength)
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100.0)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50.0)
    featured["rsi_14"] = rsi / 100
    featured = featured.drop(columns=["_gain", "_loss"])

    middle = _rolling_mean(featured, "Close", 20)
    standard_deviation = _rolling_std(featured, "Close", 20)
    upper = middle + 2 * standard_deviation
    lower = middle - 2 * standard_deviation
    featured["bollinger_width_20"] = (upper - lower) / middle
    featured["bollinger_position_20"] = (close - lower) / (upper - lower).replace(0, np.nan)

    featured["high_low_range"] = (featured["High"] - featured["Low"]) / close
    daily_range = (featured["High"] - featured["Low"]).replace(0, np.nan)
    featured["close_location"] = (close - featured["Low"]) / daily_range
    featured["open_close_gap"] = (close - featured["Open"]) / featured["Open"].replace(0, np.nan)

    featured["volume_change_5d"] = _pct_change(featured, "Volume", 5)
    average_volume = _rolling_mean(featured, "Volume", 20).replace(0, np.nan)
    featured["volume_sma_20_ratio"] = featured["Volume"] / average_volume

    day_of_week = featured["Date"].dt.day_of_week
    month = featured["Date"].dt.month - 1
    featured["day_of_week_sin"] = np.sin(2 * np.pi * day_of_week / 5)
    featured["day_of_week_cos"] = np.cos(2 * np.pi * day_of_week / 5)
    featured["month_sin"] = np.sin(2 * np.pi * month / 12)
    featured["month_cos"] = np.cos(2 * np.pi * month / 12)

    grouped = featured.groupby("ticker", sort=False)
    daily_return = grouped["Close"].pct_change(fill_method=None)
    up_day = (daily_return > 0).astype(float).mask(daily_return.isna())
    featured["historical_up_probability_21d"] = up_day.groupby(
        featured["ticker"], sort=False
    ).transform(
        lambda values: values.shift(1).rolling(window=21, min_periods=21).mean()
    )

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

    featured["target_date"] = grouped["Date"].shift(-horizon_sessions)
    next_close = grouped["Close"].shift(-horizon_sessions)
    featured["next_return"] = next_close / close - 1
    featured["target"] = (featured["next_return"] > target_return).astype("Int64")
    featured.loc[featured["next_return"].isna(), "target"] = pd.NA

    columns_to_clean = FEATURE_COLUMNS + ["atr_14"] + [
        column for column in NEWS_FEATURE_COLUMNS if column in featured.columns
    ]
    featured[columns_to_clean] = featured[columns_to_clean].replace([np.inf, -np.inf], np.nan)
    return featured
