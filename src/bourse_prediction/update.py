from pathlib import Path

from bourse_prediction.data import default_training_start, download_market_data
from bourse_prediction.features import DEFAULT_HORIZON_SESSIONS, DEFAULT_TARGET_RETURN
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
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
    skip_missing: bool = False,
) -> dict:
    if tickers is None:
        if Path(model_path).exists():
            tickers = load_model(model_path).get("tickers") or None
        if not tickers:
            tickers = get_universe(DEFAULT_UNIVERSE)

    training_start = start or default_training_start()
    if skip_missing:
        data = download_market_data(
            tickers, start=training_start, end=end, skip_missing=True
        )
    else:
        data = download_market_data(tickers, start=training_start, end=end)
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
        horizon_sessions=horizon_sessions,
        target_return=target_return,
    )
    save_model(artifact, model_path)
    return artifact
