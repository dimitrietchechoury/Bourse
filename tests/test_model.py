import numpy as np
import pandas as pd
import pytest

from bourse_prediction.model import (
    evaluate_predictions,
    load_model,
    predict_latest,
    save_model,
    train_model,
)


def test_evaluate_predictions_applies_confidence_threshold():
    metrics = evaluate_predictions(
        np.array([1, 0, 1, 0]),
        np.array([0.8, 0.2, 0.6, 0.7]),
    )
    assert metrics["accuracy"] == 0.75
    assert metrics["confident_rows"] == 2
    assert metrics["coverage"] == 0.5
    assert metrics["confident_accuracy"] == 1.0


def test_train_predict_and_save_model(market_data, tmp_path):
    artifact = train_model(market_data, n_splits=3)
    assert artifact["metrics"]["rows"] > 0
    assert set(artifact["tickers"]) == {"AAA", "BBB"}

    predictions = predict_latest(artifact, market_data)
    assert len(predictions) == 2
    assert set(predictions["signal"]).issubset({"hausse", "baisse", "neutre"})
    assert np.allclose(
        predictions["probability_hausse"] + predictions["probability_baisse"],
        1,
    )
    confident = predictions[predictions["signal"] != "neutre"]
    assert (confident["confidence"] >= 0.75).all()

    model_path = tmp_path / "model.joblib"
    save_model(artifact, model_path)
    restored = load_model(model_path)
    restored_predictions = predict_latest(restored, market_data)
    pd.testing.assert_frame_equal(predictions, restored_predictions)


def test_train_rejects_invalid_threshold(market_data):
    with pytest.raises(ValueError):
        train_model(market_data, threshold=0.4)
