from pathlib import Path

import pandas as pd

from bourse_prediction.data import default_training_start, download_market_data
from bourse_prediction.model import load_model, predict_latest
from bourse_prediction.news import add_news_features


def get_daily_bets(
    model_path: str | Path,
    tickers: list[str] | None = None,
    data: pd.DataFrame | None = None,
    news_data: pd.DataFrame | None = None,
    skip_missing: bool = False,
) -> pd.DataFrame:
    artifact = load_model(model_path)
    needs_news = any(
        column.startswith("news_") for column in artifact.get("feature_columns", [])
    )
    if needs_news and news_data is None:
        raise ValueError("Ce modèle utilise l'actualité ; fournissez les actualités.")
    if data is None:
        if skip_missing:
            data = download_market_data(
                tickers or artifact.get("tickers") or [],
                start=default_training_start(),
                skip_missing=True,
            )
        else:
            data = download_market_data(tickers or artifact.get("tickers") or [])
    artifact_tickers = set(artifact.get("tickers", []))
    requested_tickers = set(tickers) if tickers is not None else set(data["ticker"].unique())
    if artifact_tickers and not requested_tickers.issubset(artifact_tickers):
        missing = sorted(requested_tickers - artifact_tickers)
        raise ValueError(
            "Le modèle n'a pas été entraîné sur ces tickers : "
            f"{', '.join(missing)}. Entraînez-le avec le même univers."
        )
    if news_data is not None:
        data = add_news_features(data, news_data)
    predictions = predict_latest(artifact, data)
    bets = predictions[predictions["signal"] != "neutre"].copy()
    return bets.sort_values(["signal", "ticker"]).reset_index(drop=True)
