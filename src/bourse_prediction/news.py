import re
from pathlib import Path

import numpy as np
import pandas as pd

from bourse_prediction.features import NEWS_CATEGORIES, NEWS_FEATURE_COLUMNS

NEWS_COLUMNS = [
    "id",
    "ticker",
    "PublishedAt",
    "Date",
    "title",
    "publisher",
    "url",
    "category",
]
GENERAL_NEWS_FEEDS = {
    "finance": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "economie": "https://www.lemonde.fr/economie/rss_full.xml",
    "politique": "https://feeds.bbci.co.uk/news/politics/rss.xml",
}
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
    if "category" not in frame.columns:
        frame["category"] = "finance"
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
    frame["category"] = frame["category"].map(
        lambda value: "finance" if pd.isna(value) else str(value).lower()
    )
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


def download_general_news() -> pd.DataFrame:
    import urllib.request
    import xml.etree.ElementTree as ET
    from email.utils import parsedate_to_datetime

    rows = []
    for category, feed_url in GENERAL_NEWS_FEEDS.items():
        try:
            request = urllib.request.Request(
                feed_url, headers={"User-Agent": "BoursePrediction/1.0"}
            )
            with urllib.request.urlopen(request, timeout=20) as response:
                root = ET.fromstring(response.read())
        except Exception:
            continue
        publisher = root.findtext(".//channel/title") or category
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            published = (
                item.findtext("pubDate") or item.findtext("date") or ""
            )
            try:
                published_at = pd.to_datetime(
                    parsedate_to_datetime(published), utc=True
                )
            except (TypeError, ValueError):
                published_at = pd.to_datetime(
                    published, utc=True, errors="coerce"
                )
            if not title or pd.isna(published_at):
                continue
            rows.append(
                {
                    "id": link or f"{category}:{published_at.isoformat()}:{title}",
                    "ticker": "ALL",
                    "PublishedAt": published_at.tz_convert(None).isoformat(),
                    "Date": published_at.date().isoformat(),
                    "title": title,
                    "publisher": str(publisher),
                    "url": link,
                    "category": category,
                }
            )
    if not rows:
        raise ValueError("Aucune actualité générale récupérée depuis les flux RSS")
    return _normalize_news(pd.DataFrame(rows))


def load_news_csv(path: str | Path) -> pd.DataFrame:
    return _normalize_news(pd.read_csv(path))


def update_news_csv(
    path: str | Path, tickers: list[str], include_general: bool = False
) -> pd.DataFrame:
    output = Path(path)
    existing = (
        load_news_csv(output)
        if output.exists()
        else pd.DataFrame(columns=NEWS_COLUMNS)
    )
    frames = [existing]
    errors = []
    if tickers:
        try:
            frames.append(download_news(tickers))
        except ValueError as exc:
            errors.append(str(exc))
    if include_general:
        try:
            frames.append(download_general_news())
        except ValueError as exc:
            errors.append(str(exc))
    if len(frames) == 1:
        raise ValueError(" ; ".join(errors) or "Aucune source d'actualités")
    combined = _normalize_news(pd.concat(frames, ignore_index=True))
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
    daily = (
        news.groupby(["ticker", "Date", "category"])
        .agg(
            news_count=("id", "count"),
            news_sentiment_sum=("sentiment", "sum"),
        )
        .reset_index()
    )

    frames = []
    for ticker, market in result.groupby("ticker", sort=False):
        calendar = pd.date_range(market["Date"].min(), market["Date"].max(), freq="D")
        ticker_daily = daily[daily["ticker"].isin([ticker, "ALL"])]
        overall = (
            ticker_daily.groupby("Date")[["news_count", "news_sentiment_sum"]]
            .sum()
            .reindex(calendar)
            .fillna(0)
        )
        count = overall["news_count"].astype(float)
        sentiment_sum = overall["news_sentiment_sum"].astype(float)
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
        for category in NEWS_CATEGORIES:
            category_daily = (
                ticker_daily[ticker_daily["category"] == category]
                .groupby("Date")[["news_count", "news_sentiment_sum"]]
                .sum()
                .reindex(calendar)
                .fillna(0)
            )
            category_count = category_daily["news_count"].astype(float)
            category_sentiment = category_daily["news_sentiment_sum"].astype(float)
            rolling_count = (
                category_count.rolling(5, min_periods=1).sum().replace(0, np.nan)
            )
            features[f"news_count_{category}_5d"] = category_count.rolling(
                5, min_periods=1
            ).sum()
            features[f"news_sentiment_{category}_5d"] = (
                category_sentiment.rolling(5, min_periods=1).sum() / rolling_count
            ).fillna(0)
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
