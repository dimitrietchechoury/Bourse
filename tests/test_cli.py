import json

import pandas as pd

from bourse_prediction.cli import main
from bourse_prediction.data import load_csv


def test_cli_train_and_predict_csv(market_data, tmp_path, capsys):
    data_path = tmp_path / "prices.csv"
    model_path = tmp_path / "model.joblib"
    output_path = tmp_path / "predictions.csv"
    market_data.to_csv(data_path, index=False)

    assert main(
        [
            "train",
            "--start",
            "2021-01-01",
            "--data",
            str(data_path),
            "--no-refresh",
            "--folds",
            "3",
            "--models",
            "logistic_regression",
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
            "--no-refresh",
            "--model",
            str(model_path),
            "--output",
            str(output_path),
        ]
    ) == 0
    predictions = pd.read_csv(output_path)
    assert len(predictions) == 2
    assert set(predictions["signal"]).issubset({"hausse", "neutre"})
    assert "expected_return" in predictions.columns


def test_cli_backtest_csv(market_data, tmp_path, capsys):
    data_path = tmp_path / "prices.csv"
    output_dir = tmp_path / "backtest"
    market_data.to_csv(data_path, index=False)

    assert main(
        [
            "backtest",
            "--data",
            str(data_path),
            "--no-refresh",
            "--folds",
            "3",
            "--models",
            "logistic_regression",
            "--capital",
            "1000",
            "--mode",
            "long-short",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["summary"]["initial_capital"] == 1000
    assert output["summary"]["take_profit_return"] == 0.015
    assert output["summary"]["stop_loss_return"] == 0.02
    assert (output_dir / "signals.csv").exists()
    assert (output_dir / "daily.csv").exists()
    assert (output_dir / "summary.json").exists()


def test_cli_train_refreshes_csv_by_default(market_data, tmp_path, monkeypatch, capsys):
    data_path = tmp_path / "prices.csv"
    model_path = tmp_path / "model.joblib"
    market_data.to_csv(data_path, index=False)
    calls = []

    def fake_update(path, tickers, default_ticker=None):
        calls.append((path, tickers, default_ticker))
        return load_csv(path, default_ticker=default_ticker)

    monkeypatch.setattr("bourse_prediction.cli.update_csv", fake_update)
    assert main(
        [
            "train",
            "--start",
            "2021-01-01",
            "--data",
            str(data_path),
            "--folds",
            "3",
            "--models",
            "logistic_regression",
            "--output",
            str(model_path),
        ]
    ) == 0
    assert calls == [(str(data_path), ["AAA", "BBB"], None)]
    capsys.readouterr()


def test_cli_trend_backtest_csv(market_data, tmp_path, capsys):
    data_path = tmp_path / "prices.csv"
    output_dir = tmp_path / "trend-backtest"
    market_data.to_csv(data_path, index=False)

    assert main(
        [
            "backtest",
            "--data",
            str(data_path),
            "--no-refresh",
            "--strategy",
            "trend",
            "--mode",
            "long",
            "--min-price",
            "0",
            "--min-dollar-volume",
            "0",
            "--fees",
            "0",
            "--slippage",
            "0",
            "--output-dir",
            str(output_dir),
        ]
    ) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["strategy"] == "trend"
    assert output["summary"]["strategy"] == "trend_atr"
    assert (output_dir / "daily.csv").exists()
    assert (output_dir / "trades.csv").exists()
    assert (output_dir / "summary.json").exists()


def test_cli_news_update_collects_general_news(tmp_path, monkeypatch, capsys):
    calls = {}

    def fake_update(path, tickers, include_general=False):
        calls["tickers"] = tickers
        calls["include_general"] = include_general
        return pd.DataFrame(
            {
                "ticker": ["AAA", "ALL"],
                "Date": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            }
        )

    monkeypatch.setattr("bourse_prediction.cli.update_news_csv", fake_update)
    assert main(
        [
            "news-update",
            "--data",
            str(tmp_path / "news.csv"),
            "--tickers",
            "AAA",
        ]
    ) == 0
    assert calls == {"tickers": ["AAA"], "include_general": True}
    capsys.readouterr()
