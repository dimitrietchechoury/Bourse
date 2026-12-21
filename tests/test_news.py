import pandas as pd

from bourse_prediction.features import NEWS_FEATURE_COLUMNS
from bourse_prediction.model import create_dataset
from bourse_prediction.news import (
    NEWS_COLUMNS,
    add_news_features,
    download_general_news,
    download_news,
    load_news_csv,
    score_sentiment,
    update_news_csv,
)


def news_frame(identifier, date, title, ticker="AAA", category="finance"):
    return pd.DataFrame(
        [
            {
                "id": identifier,
                "ticker": ticker,
                "PublishedAt": f"{date}T10:00:00Z",
                "Date": date,
                "title": title,
                "publisher": "Example",
                "url": f"https://example.com/{identifier}",
                "category": category,
            }
        ],
        columns=NEWS_COLUMNS,
    )


def test_score_sentiment():
    assert score_sentiment("Stocks surge after strong profit growth") > 0
    assert score_sentiment("Shares plunge after loss warning") < 0
    assert score_sentiment("Company announces meeting") == 0


def test_download_news_parses_yfinance_structures(monkeypatch):
    import yfinance as yf

    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        @property
        def news(self):
            return [
                {
                    "id": "new",
                    "content": {
                        "title": "Stocks surge after strong profit growth",
                        "pubDate": "2026-12-20T10:00:00Z",
                        "provider": {"displayName": "Example"},
                        "canonicalUrl": {"url": "https://example.com/new"},
                    },
                },
                {
                    "title": "Shares plunge after loss warning",
                    "providerPublishTime": 1700000000,
                    "publisher": "Old",
                    "link": "https://example.com/old",
                },
            ]

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    news = download_news(["AAA"])
    assert len(news) == 2
    assert set(news["title"]) == {
        "Stocks surge after strong profit growth",
        "Shares plunge after loss warning",
    }
    assert news["publisher"].tolist() == ["Old", "Example"]


def test_update_news_csv_merges_without_duplicates(tmp_path, monkeypatch):
    path = tmp_path / "news.csv"
    existing = news_frame("n1", "2024-01-02", "Stocks surge")
    existing.to_csv(path, index=False)
    downloaded = pd.concat(
        [
            existing,
            news_frame("n2", "2024-01-03", "Shares plunge"),
        ],
        ignore_index=True,
    )
    monkeypatch.setattr(
        "bourse_prediction.news.download_news",
        lambda tickers: downloaded,
    )
    updated = update_news_csv(path, ["AAA"])
    assert len(updated) == 2
    assert len(load_news_csv(path)) == 2


def test_add_news_features_uses_previous_day_news():
    market = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "ticker": "AAA",
            "Open": [10, 11, 12],
            "High": [12, 13, 14],
            "Low": [9, 10, 11],
            "Close": [11, 12, 13],
            "Volume": [1000, 1100, 1200],
        }
    )
    news = news_frame("n1", "2024-01-03", "Stocks surge after strong profit growth")
    featured = add_news_features(market, news)
    before = featured[featured["Date"] == pd.Timestamp("2024-01-03")].iloc[0]
    after = featured[featured["Date"] == pd.Timestamp("2024-01-04")].iloc[0]
    assert before["news_count_1d"] == 0
    assert after["news_count_1d"] == 1
    assert after["news_sentiment_1d"] > 0


def test_news_features_are_included_in_dataset(market_data):
    augmented = add_news_features(market_data, pd.DataFrame(columns=NEWS_COLUMNS))
    _, feature_columns = create_dataset(augmented)
    assert set(NEWS_FEATURE_COLUMNS).issubset(feature_columns)


def test_download_general_news_parses_rss(monkeypatch):
    rss = b"""<?xml version='1.0' encoding='UTF-8'?>
    <rss version='2.0'><channel><title>Example Finance</title>
    <item><title>Stocks surge after strong profit growth</title>
    <link>https://example.com/general</link>
    <pubDate>Fri, 03 Jan 2024 10:00:00 GMT</pubDate></item>
    </channel></rss>
    """

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return rss

    monkeypatch.setattr(
        "bourse_prediction.news.GENERAL_NEWS_FEEDS",
        {"finance": "https://example.com/feed.xml"},
    )
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda request, timeout: FakeResponse()
    )
    news = download_general_news()
    assert news[["ticker", "category", "title"]].to_dict("records") == [
        {
            "ticker": "ALL",
            "category": "finance",
            "title": "Stocks surge after strong profit growth",
        }
    ]


def test_general_news_is_replicated_with_category_features():
    market = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2024-01-02", "2024-01-03", "2024-01-04"] * 2
            ),
            "ticker": ["AAA"] * 3 + ["BBB"] * 3,
            "Open": [10, 11, 12] * 2,
            "High": [12, 13, 14] * 2,
            "Low": [9, 10, 11] * 2,
            "Close": [11, 12, 13] * 2,
            "Volume": [1000, 1100, 1200] * 2,
        }
    )
    news = news_frame(
        "general",
        "2024-01-03",
        "Stocks surge after strong profit growth",
        ticker="ALL",
        category="politique",
    )
    featured = add_news_features(market, news)
    for ticker in ["AAA", "BBB"]:
        before = featured[
            (featured["ticker"] == ticker)
            & (featured["Date"] == pd.Timestamp("2024-01-03"))
        ].iloc[0]
        after = featured[
            (featured["ticker"] == ticker)
            & (featured["Date"] == pd.Timestamp("2024-01-04"))
        ].iloc[0]
        assert before["news_count_politique_5d"] == 0
        assert after["news_count_politique_5d"] == 1
        assert after["news_sentiment_politique_5d"] > 0
        assert after["news_count_finance_5d"] == 0
