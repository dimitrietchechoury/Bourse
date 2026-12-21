import pandas as pd
import pytest

from bourse_prediction.data import RAW_COLUMNS, download_market_data, load_csv, update_csv


def test_load_csv_normalizes_columns_and_default_ticker(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "open": [10, 11],
            "high": [12, 13],
            "low": [9, 10],
            "close": [11, 12],
            "volume": [1000, 1100],
        }
    ).to_csv(path, index=False)
    loaded = load_csv(path, default_ticker="AAA")
    assert list(loaded.columns) == RAW_COLUMNS
    assert loaded["ticker"].unique().tolist() == ["AAA"]
    assert pd.api.types.is_datetime64_any_dtype(loaded["Date"])


def test_load_csv_preserves_local_calendar_date(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-02 00:00:00+01:00"],
            "ticker": ["AAA"],
            "Open": [10],
            "High": [12],
            "Low": [9],
            "Close": [11],
            "Volume": [1000],
        }
    ).to_csv(path, index=False)
    loaded = load_csv(path)
    assert loaded["Date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-02"]


def test_load_csv_requires_a_ticker(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-02"],
            "Open": [10],
            "High": [12],
            "Low": [9],
            "Close": [11],
            "Volume": [1000],
        }
    ).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_csv(path)


def test_download_market_data_combines_tickers(monkeypatch):
    import yfinance as yf

    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, **options):
            assert options["start"] == "2024-01-01"
            index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date")
            return pd.DataFrame(
                {
                    "Open": [10, 11],
                    "High": [12, 13],
                    "Low": [9, 10],
                    "Close": [11, 12],
                    "Volume": [1000, 1100],
                },
                index=index,
            )

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    data = download_market_data(["AAA", "BBB"], start="2024-01-01")
    assert len(data) == 4
    assert set(data["ticker"]) == {"AAA", "BBB"}


def test_update_csv_merges_and_writes_latest_data(tmp_path, monkeypatch):
    path = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "Date": ["2024-01-02", "2024-01-03"],
            "ticker": ["AAA", "AAA"],
            "Open": [10, 11],
            "High": [12, 13],
            "Low": [9, 10],
            "Close": [11, 12],
            "Volume": [1000, 1100],
        }
    ).to_csv(path, index=False)

    def fake_download(tickers, start=None, end=None):
        assert tickers == ["AAA"]
        assert start == "2024-01-03"
        return pd.DataFrame(
            {
                "Date": ["2024-01-03", "2024-01-04"],
                "ticker": ["AAA", "AAA"],
                "Open": [12, 13],
                "High": [14, 15],
                "Low": [11, 12],
                "Close": [13, 14],
                "Volume": [1200, 1300],
            }
        )

    monkeypatch.setattr("bourse_prediction.data.download_market_data", fake_download)
    updated = update_csv(path, ["AAA"])
    assert len(updated) == 3
    assert len(load_csv(path)) == 3
    assert updated["Date"].max() == pd.Timestamp("2024-01-04")


def test_download_market_data_skips_missing_tickers(monkeypatch):
    import yfinance as yf

    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, **options):
            if self.ticker == "BAD":
                return pd.DataFrame()
            index = pd.DatetimeIndex(["2024-01-02"], name="Date")
            return pd.DataFrame(
                {
                    "Open": [10],
                    "High": [12],
                    "Low": [9],
                    "Close": [11],
                    "Volume": [1000],
                },
                index=index,
            )

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    data = download_market_data(["AAA", "BAD"], skip_missing=True)
    assert data["ticker"].unique().tolist() == ["AAA"]
    assert data.attrs["skipped_tickers"] == ["BAD"]
    with pytest.raises(ValueError):
        download_market_data(["BAD"])


def test_download_market_data_batches_and_skips_missing(monkeypatch):
    import yfinance as yf

    symbols = [f"T{index}" for index in range(21)]
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="Date")
    fields = ["Open", "High", "Low", "Close", "Volume"]
    columns = pd.MultiIndex.from_product([symbols, fields])
    data = pd.DataFrame(0.0, index=dates, columns=columns)
    values = {"Open": 10, "High": 12, "Low": 9, "Close": 11, "Volume": 1000}
    for symbol in symbols:
        for field, value in values.items():
            data[(symbol, field)] = value
    for field in fields:
        data[("T20", field)] = float("nan")

    def fake_download(batch, **kwargs):
        assert batch == symbols
        return data

    monkeypatch.setattr(yf, "download", fake_download)
    result = download_market_data(symbols, skip_missing=True)
    assert result["ticker"].nunique() == 20
    assert result.attrs["skipped_tickers"] == ["T20"]
