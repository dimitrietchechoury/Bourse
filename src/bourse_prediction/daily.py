from pathlib import Path

import pandas as pd

from bourse_prediction.data import download_market_data
from bourse_prediction.model import load_model, predict_latest
from bourse_prediction.news import add_news_features


def get_daily_bets(
    model_path: str | Path,
    tickers: list[str] | None = None,
    data: pd.DataFrame | None = None,
    news_data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    artifact = load_model(model_path)
    needs_news = any(
        column.startswith("news_") for column in artifact.get("feature_columns", [])
    )
    if needs_news and news_data is None:
        raise ValueError("Ce modèle utilise l'actualité ; fournissez les actualités.")
    if data is None:
        data = download_market_data(tickers or artifact.get("tickers") or [])
    if news_data is not None:
        data = add_news_features(data, news_data)
    predictions = predict_latest(artifact, data)
    bets = predictions[predictions["signal"] != "neutre"].copy()
    return bets.sort_values(["signal", "ticker"]).reset_index(drop=True)
