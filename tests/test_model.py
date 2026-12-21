import numpy as np
import pandas as pd
import pytest

from bourse_prediction.model import (
    evaluate_predictions,
    load_model,
    nested_walk_forward_predictions,
    predict_latest,
    save_model,
    train_best_model,
    train_model,
)


def test_evaluate_predictions_applies_confidence_threshold():
    metrics = evaluate_predictions(
        np.array([1, 0, 1, 0]),
        np.array([0.8, 0.2, 0.6, 0.7]),
        threshold=0.65,
    )
    assert metrics["accuracy"] == 0.75
    assert metrics["confident_rows"] == 3
    assert metrics["coverage"] == 0.75
    assert metrics["confident_accuracy"] == pytest.approx(2 / 3)
    assert metrics["selective_score"] == pytest.approx(0.5)


def test_train_predict_and_save_model(market_data, tmp_path):
    artifact = train_model(market_data, n_splits=3)
    assert artifact["metrics"]["rows"] > 0
    assert artifact["horizon_sessions"] == 1
    assert artifact["target_return"] == 0.0175
    assert artifact["strict_probability"] is True
    assert artifact["threshold"] == 0.70
    assert artifact["regressor"] is not None
    assert artifact["regression_model_name"] == "ridge"
    assert artifact["regression_metrics"]["rows"] > 0
    assert set(artifact["tickers"]) == {"AAA", "BBB"}

    predictions = predict_latest(artifact, market_data)
    assert len(predictions) == 2
    assert (
        pd.to_datetime(predictions["prediction_date"])
        > pd.to_datetime(predictions["Date"])
    ).all()
    assert set(predictions["signal"]).issubset({"hausse", "neutre"})
    assert np.allclose(
        predictions["probability_hausse"] + predictions["probability_baisse"],
        1,
    )
    confident = predictions[predictions["signal"] != "neutre"]
    assert (confident["confidence"] > 0.70).all()
    assert (confident["probability_hausse"] > 0.70).all()
    assert (confident["expected_return"] > 0.0175).all()
    assert "expected_return" in predictions.columns

    model_path = tmp_path / "model.joblib"
    save_model(artifact, model_path)
    restored = load_model(model_path)
    restored_predictions = predict_latest(restored, market_data)
    pd.testing.assert_frame_equal(predictions, restored_predictions)


def test_train_rejects_invalid_threshold(market_data):
    with pytest.raises(ValueError):
        train_model(market_data, threshold=0.4)


def test_train_best_model_compares_candidates(market_data):
    artifact = train_best_model(
        market_data,
        n_splits=3,
        model_names=["logistic_regression", "random_forest"],
    )
    assert artifact["model_name"] in {"logistic_regression", "random_forest"}
    assert len(artifact["model_comparison"]) == 2
    assert artifact["metrics"]["rows"] > 0


def test_nested_walk_forward_tracks_selected_model(market_data):
    predictions = nested_walk_forward_predictions(
        market_data,
        n_splits=3,
        model_names=["logistic_regression", "random_forest"],
        inner_splits=2,
    )
    assert "model_name" in predictions.columns
    assert set(predictions["model_name"]).issubset(
        {"logistic_regression", "random_forest"}
    )


def test_additional_classifiers_and_regressors_are_registered():
    from bourse_prediction.model import MODEL_NAMES, REGRESSION_MODEL_NAMES

    assert {"extra_trees", "gradient_boosting"}.issubset(MODEL_NAMES)
    assert {"ridge", "extra_trees", "gradient_boosting"}.issubset(
        REGRESSION_MODEL_NAMES
    )


def test_signals_are_long_only_strictly_above_70_percent():
    from bourse_prediction.model import signals_from_probabilities

    signals, _ = signals_from_probabilities(
        np.array([0.80, 0.20, 0.70, 0.69]), threshold=0.70
    )
    assert signals.tolist() == ["hausse", "neutre", "neutre", "neutre"]


def test_signals_require_expected_return_and_probability():
    from bourse_prediction.model import signals_from_probabilities

    signals, _ = signals_from_probabilities(
        np.array([0.80, 0.80, 0.70, 0.71]),
        threshold=0.70,
        expected_return=np.array([0.02, 0.0175, 0.02, 0.02]),
        target_return=0.0175,
    )
    assert signals.tolist() == ["hausse", "neutre", "neutre", "hausse"]


def test_predict_requires_retrained_artifact(market_data):
    artifact = train_model(market_data, n_splits=3)
    artifact.pop("target_return")
    with pytest.raises(ValueError, match="reentra"):
        predict_latest(artifact, market_data)

    artifact = train_model(market_data, n_splits=3)
    artifact.pop("regressor")
    with pytest.raises(ValueError, match="reentra"):
        predict_latest(artifact, market_data)

    artifact = train_model(market_data, n_splits=3)
    artifact.pop("strict_probability")
    with pytest.raises(ValueError, match="reentra"):
        predict_latest(artifact, market_data)
