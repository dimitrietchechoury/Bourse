import pandas as pd
import pytest

from bourse_prediction.daily import get_daily_bets
from bourse_prediction.model import predict_latest, save_model, train_model


def test_get_daily_bets_returns_only_confident_signals(market_data, tmp_path):
    artifact = train_model(market_data, n_splits=3)
    model_path = tmp_path / "model.joblib"
    save_model(artifact, model_path)

    bets = get_daily_bets(model_path, data=market_data)
    predictions = predict_latest(artifact, market_data)
    expected = predictions[predictions["signal"] == "hausse"].sort_values(
        ["signal", "ticker"]
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(bets, expected)
    assert set(bets["signal"]).issubset({"hausse"})
    assert (bets["confidence"] >= 0.75).all()
    assert (bets["probability_hausse"] >= 0.75).all()
    assert (bets["expected_return"] > 0.02).all()


def test_get_daily_bets_rejects_unknown_universe(market_data, tmp_path):
    artifact = train_model(market_data, n_splits=3)
    model_path = tmp_path / "model.joblib"
    save_model(artifact, model_path)
    with pytest.raises(ValueError, match="même univers"):
        get_daily_bets(model_path, tickers=["SPY"], data=market_data)
