import re
from pathlib import Path

import numpy as np
import pandas as pd

from bourse_prediction.features import NEWS_FEATURE_COLUMNS

NEWS_COLUMNS = ["id", "ticker", "PublishedAt", "Date", "title", "publisher", "url"]
POSITIVE_WORDS = {
    "achievement",
    "beat",
    "beats",
    "bon",
    "bénéfice",
    "buy",
    "excellent",
    "gain",
    "gains",
    "growth",
    "hausse",
    "outperform",
    "positive",
    "profit",
    "profits",
    "raise",
    "raises",
    "record",
    "strong",
    "success",
    "surge",
    "upgrade",
    "upgraded",
}
NEGATIVE_WORDS = {
    "baisse",
    "cut",
    "cuts",
    "debt",
    "decline",
    "downgrade",
    "downgraded",
    "fall",
    "falls",
    "fine",
    "faible",
    "loss",
    "losses",
    "mauvais",
    "miss",
    "misses",
    "negative",
    "perte",
    "plunge",
    "risk",
    "lawsuit",
    "underperform",
    "warning",
}


def score_sentiment(title: str) -> float:
    words = re.findall(r"\b\w+\b", str(title).lower())
    positive = sum(word in POSITIVE_WORDS for word in words)
    negative = sum(word in NEGATIVE_WORDS for word in words)
    total = positive + negative
    return (positive - negative) / total if total else 0.0


def _normalize_news(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=NEWS_COLUMNS)
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    aliases = {
        "published_at": "PublishedAt",
        "publishedat": "PublishedAt",
        "date": "Date",
        "symbol": "ticker",
    }
    frame = frame.rename(columns=aliases)
    missing = [column for column in NEWS_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Colonnes d'actualités manquantes : {', '.join(missing)}")
    frame = frame[NEWS_COLUMNS].copy()
    if pd.api.types.is_numeric_dtype(frame["PublishedAt"]):
        frame["PublishedAt"] = pd.to_datetime(
            frame["PublishedAt"], unit="s", utc=True, errors="coerce"
        )
    else:
        frame["PublishedAt"] = pd.to_datetime(
            frame["PublishedAt"], utc=True, errors="coerce"
        )
    frame["PublishedAt"] = frame["PublishedAt"].dt.tz_convert(None)
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    frame["Date"] = frame["Date"].fillna(frame["PublishedAt"].dt.normalize())
    frame = frame.dropna(subset=["id", "ticker", "PublishedAt", "Date"])
    frame["ticker"] = frame["ticker"].astype(str)
    frame["title"] = frame["title"].fillna("").astype(str)
    frame["publisher"] = frame["publisher"].fillna("").astype(str)
    frame["url"] = frame["url"].fillna("").astype(str)
    frame = frame.drop_duplicates(subset=["id"], keep="last")
    return frame.sort_values(["ticker", "PublishedAt"]).reset_index(drop=True)


def _parse_news_item(item: dict, ticker: str) -> dict | None:
    content = item.get("content") or item
    title = content.get("title") or item.get("title")
    published = (
        content.get("pubDate")
        or content.get("providerPublishTime")
        or item.get("providerPublishTime")
    )
    if isinstance(published, (int, float)):
        published = pd.to_datetime(published, unit="s", utc=True).isoformat()
    try:
        published_at = pd.to_datetime(published, utc=True)
    except (TypeError, ValueError):
        return None
    if not title or published_at is pd.NaT:
        return None

    provider = content.get("provider") or {}
    publisher = (
        provider.get("displayName") if isinstance(provider, dict) else provider
    )
    publisher = publisher or content.get("publisher") or item.get("publisher") or ""
    canonical = content.get("canonicalUrl") or {}
    url = canonical.get("url") if isinstance(canonical, dict) else canonical
    url = url or content.get("clickThroughUrl") or item.get("link") or ""
    identifier = item.get("id") or content.get("id") or url or title
    if not identifier:
        return None
    return {
        "id": str(identifier),
        "ticker": ticker,
        "PublishedAt": published_at.isoformat(),
        "Date": published_at.date().isoformat(),
        "title": str(title),
        "publisher": str(publisher),
        "url": str(url),
    }


def download_news(tickers: list[str]) -> pd.DataFrame:
    import yfinance as yf

    unique_tickers = list(dict.fromkeys(tickers))
    if not unique_tickers:
        raise ValueError("Au moins un ticker est obligatoire")
    frames = []
    for ticker in unique_tickers:
        items = yf.Ticker(ticker).news or []
        rows = []
        for item in items:
            row = _parse_news_item(item, ticker)
            if row is not None:
                rows.append(row)
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        raise ValueError("Aucune actualité récupérée pour les tickers demandés")
    return _normalize_news(pd.concat(frames, ignore_index=True))


def load_news_csv(path: str | Path) -> pd.DataFrame:
    return _normalize_news(pd.read_csv(path))


def update_news_csv(path: str | Path, tickers: list[str]) -> pd.DataFrame:
    output = Path(path)
    existing = load_news_csv(output) if output.exists() else pd.DataFrame(columns=NEWS_COLUMNS)
    downloaded = download_news(tickers)
    combined = _normalize_news(pd.concat([existing, downloaded], ignore_index=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    combined.to_csv(temporary, index=False)
    temporary.replace(output)
    return combined


def add_news_features(market_data: pd.DataFrame, news_data: pd.DataFrame) -> pd.DataFrame:
    result = market_data.copy()
    result["Date"] = pd.to_datetime(result["Date"])
    result = result.drop(
        columns=[column for column in NEWS_FEATURE_COLUMNS if column in result.columns]
    )
    if news_data is None or news_data.empty:
        for column in NEWS_FEATURE_COLUMNS:
            result[column] = 0.0
        return result

    news = _normalize_news(news_data)
    if news.empty:
        for column in NEWS_FEATURE_COLUMNS:
            result[column] = 0.0
        return result
    news["sentiment"] = news["title"].map(score_sentiment)
    daily = news.groupby(["ticker", "Date"]).agg(
        news_count=("id", "count"),
        news_sentiment_sum=("sentiment", "sum"),
    ).reset_index()

    frames = []
    for ticker, market in result.groupby("ticker", sort=False):
        calendar = pd.date_range(market["Date"].min(), market["Date"].max(), freq="D")
        ticker_daily = daily[daily["ticker"] == ticker].set_index("Date").reindex(calendar)
        count = ticker_daily["news_count"].fillna(0).astype(float)
        sentiment_sum = ticker_daily["news_sentiment_sum"].fillna(0).astype(float)
        features = pd.DataFrame(index=calendar)
        features["news_count_1d"] = count
        features["news_count_5d"] = count.rolling(5, min_periods=1).sum()
        features["news_count_21d"] = count.rolling(21, min_periods=1).sum()
        features["news_sentiment_1d"] = (
            sentiment_sum / count.replace(0, np.nan)
        ).fillna(0)
        for window in [5, 21]:
            rolling_count = count.rolling(window, min_periods=1).sum().replace(0, np.nan)
            rolling_sentiment = (
                sentiment_sum.rolling(window, min_periods=1).sum() / rolling_count
            )
            features[f"news_sentiment_{window}d"] = rolling_sentiment.fillna(0)
        features = features.shift(1).fillna(0)
        features["ticker"] = ticker
        features["Date"] = calendar
        frames.append(features.reset_index(drop=True))

    if not frames:
        return result
    news_features = pd.concat(frames, ignore_index=True)
    result = result.merge(news_features, on=["ticker", "Date"], how="left")
    result[NEWS_FEATURE_COLUMNS] = result[NEWS_FEATURE_COLUMNS].fillna(0)
    return result.sort_values(["ticker", "Date"]).reset_index(drop=True)
