from pathlib import Path

from bourse_prediction.data import download_market_data
from bourse_prediction.model import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    load_model,
    save_model,
    train_best_model,
)
from bourse_prediction.news import add_news_features, load_news_csv, update_news_csv
from bourse_prediction.universes import DEFAULT_UNIVERSE, get_universe


def update_model(
    model_path: str | Path,
    tickers: list[str] | None = None,
    news_path: str | Path | None = None,
    include_news: bool = True,
    include_general_news: bool = True,
    start: str | None = None,
    end: str | None = None,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
    model_names: list[str] | None = None,
) -> dict:
    if tickers is None:
        if Path(model_path).exists():
            tickers = load_model(model_path).get("tickers") or None
        if not tickers:
            tickers = get_universe(DEFAULT_UNIVERSE)

    data = download_market_data(tickers, start=start, end=end)
    if include_news and news_path:
        update_news_csv(
            news_path, tickers, include_general=include_general_news
        )
        news_data = load_news_csv(news_path)
        data = add_news_features(data, news_data)

    artifact = train_best_model(
        data,
        threshold=threshold,
        n_splits=n_splits,
        model_names=model_names,
    )
    save_model(artifact, model_path)
    return artifact
