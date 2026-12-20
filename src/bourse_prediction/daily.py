from pathlib import Path

import pandas as pd

from bourse_prediction.data import download_market_data
from bourse_prediction.model import load_model, predict_latest


def get_daily_bets(
    model_path: str | Path,
    tickers: list[str] | None = None,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    artifact = load_model(model_path)
    if data is None:
        data = download_market_data(tickers or artifact.get("tickers") or [])
    predictions = predict_latest(artifact, data)
    bets = predictions[predictions["signal"] != "neutre"].copy()
    return bets.sort_values(["signal", "ticker"]).reset_index(drop=True)
