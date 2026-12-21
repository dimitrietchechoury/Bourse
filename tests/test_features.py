import numpy as np
import pandas as pd

from bourse_prediction.features import FEATURE_COLUMNS, add_technical_features


def test_target_uses_next_session_and_one_point_seven_five_percent_threshold(market_data):
    featured = add_technical_features(market_data)
    values = featured[featured["ticker"] == "AAA"].reset_index(drop=True)
    expected = values["Close"].shift(-1) / values["Close"] - 1
    pd.testing.assert_series_equal(values["next_return"], expected, check_names=False)
    pd.testing.assert_series_equal(
        values["target_date"],
        values["Date"].shift(-1),
        check_names=False,
    )
    assert pd.isna(values["target"].iloc[-1])
    assert values["target"].iloc[0] == int(expected.iloc[0] > 0.0175)


def test_historical_up_probability_uses_previous_days(market_data):
    featured = add_technical_features(market_data)
    values = featured[featured["ticker"] == "AAA"].reset_index(drop=True)
    daily_return = values["Close"].pct_change(fill_method=None)
    expected = (daily_return > 0).astype(float).mask(daily_return.isna())
    expected = expected.shift(1).rolling(window=21, min_periods=21).mean()
    pd.testing.assert_series_equal(
        values["historical_up_probability_21d"], expected, check_names=False
    )


def test_features_contain_no_infinite_values(market_data):
    featured = add_technical_features(market_data)
    values = featured[FEATURE_COLUMNS].to_numpy(dtype=float)
    assert set(FEATURE_COLUMNS).issubset(featured.columns)
    assert not np.isinf(values).any()


def test_future_changes_do_not_affect_past_features(market_data):
    featured = add_technical_features(market_data)
    modified = market_data.copy()
    modified.loc[modified.index[-1], "Close"] *= 2
    changed = add_technical_features(modified)
    pd.testing.assert_frame_equal(
        featured[FEATURE_COLUMNS].iloc[:-1],
        changed[FEATURE_COLUMNS].iloc[:-1],
    )
