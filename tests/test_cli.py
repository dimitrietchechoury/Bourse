import json

import pandas as pd

from bourse_prediction.cli import main


def test_cli_train_and_predict_csv(market_data, tmp_path, capsys):
    data_path = tmp_path / "prices.csv"
    model_path = tmp_path / "model.joblib"
    output_path = tmp_path / "predictions.csv"
    market_data.to_csv(data_path, index=False)

    assert main(
        [
            "train",
            "--data",
            str(data_path),
            "--folds",
            "3",
            "--output",
            str(model_path),
        ]
    ) == 0
    training_output = json.loads(capsys.readouterr().out)
    assert training_output["metrics"]["rows"] > 0

    assert main(
        [
            "predict",
            "--data",
            str(data_path),
            "--model",
            str(model_path),
            "--output",
            str(output_path),
        ]
    ) == 0
    predictions = pd.read_csv(output_path)
    assert len(predictions) == 2
    assert set(predictions["signal"]).issubset({"hausse", "baisse", "neutre"})
