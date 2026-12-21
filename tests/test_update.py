from pathlib import Path

import pandas as pd

from bourse_prediction.features import NEWS_FEATURE_COLUMNS
from bourse_prediction.news import NEWS_COLUMNS
from bourse_prediction.update import update_model


def test_update_model_updates_news_trains_and_saves(market_data, tmp_path, monkeypatch):
    news_path = tmp_path / "news.csv"
    model_path = tmp_path / "model.joblib"
    news = pd.DataFrame(
        [
            {
                "id": "n1",
                "ticker": "AAA",
                "PublishedAt": "2024-01-02T10:00:00Z",
                "Date": "2024-01-02",
                "title": "Stocks surge after strong profit growth",
                "publisher": "Example",
                "url": "https://example.com/n1",
            }
        ],
        columns=NEWS_COLUMNS,
    )
    calls = {}

    def fake_download(tickers, start=None, end=None):
        calls["tickers"] = tickers
        calls["start"] = start
        return market_data

    def fake_update_news(path, tickers, include_general=False):
        calls["news_tickers"] = tickers
        calls["include_general"] = include_general
        news.to_csv(path, index=False)
        return news

    def fake_train(
        data, threshold, n_splits, model_names, horizon_sessions=1, target_return=0.0175
    ):
        calls["columns"] = set(data.columns)
        calls["horizon_sessions"] = horizon_sessions
        calls["target_return"] = target_return
        return {"model_name": "fake", "metrics": {"accuracy": 0.5}}

    def fake_save(artifact, path):
        Path(path).write_text("model")

    monkeypatch.setattr("bourse_prediction.update.download_market_data", fake_download)
    monkeypatch.setattr(
        "bourse_prediction.update.default_training_start", lambda: "2021-01-01"
    )
    monkeypatch.setattr("bourse_prediction.update.update_news_csv", fake_update_news)
    monkeypatch.setattr("bourse_prediction.update.load_news_csv", lambda path: news)
    monkeypatch.setattr("bourse_prediction.update.train_best_model", fake_train)
    monkeypatch.setattr("bourse_prediction.update.save_model", fake_save)

    artifact = update_model(
        model_path,
        tickers=["AAA"],
        news_path=news_path,
        include_news=True,
        n_splits=3,
    )
    assert artifact["model_name"] == "fake"
    assert calls["tickers"] == ["AAA"]
    assert calls["start"] == "2021-01-01"
    assert calls["news_tickers"] == ["AAA"]
    assert calls["include_general"] is True
    assert calls["horizon_sessions"] == 1
    assert calls["target_return"] == 0.0175
    assert set(NEWS_FEATURE_COLUMNS).issubset(calls["columns"])
    assert model_path.exists()
