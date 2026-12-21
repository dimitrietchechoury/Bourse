from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

RAW_COLUMNS = ["Date", "ticker", "Open", "High", "Low", "Close", "Volume"]
DEFAULT_TRAINING_YEARS = 5
_NUMERIC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
_COLUMN_ALIASES = {
    "date": "Date",
    "datetime": "Date",
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "volume": "Volume",
    "ticker": "ticker",
    "symbol": "ticker",
}


def default_training_start(
    years: int = DEFAULT_TRAINING_YEARS, today: date | None = None
) -> str:
    if years < 1:
        raise ValueError("La periode d'entrainement doit etre positive")
    current = today or datetime.now(timezone.utc).date()
    try:
        start = current.replace(year=current.year - years)
    except ValueError:
        start = current.replace(year=current.year - years, day=28)
    return start.isoformat()


def filter_market_data_by_date(
    data: pd.DataFrame, start: str | None = None, end: str | None = None
) -> pd.DataFrame:
    result = data.copy()
    dates = pd.to_datetime(result["Date"])
    if start is not None:
        result = result[dates >= pd.Timestamp(start)]
        dates = dates.loc[result.index]
    if end is not None:
        result = result[dates < pd.Timestamp(end)]
    return result.copy()


def validate_market_data(data: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in RAW_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Colonnes obligatoires manquantes : {', '.join(missing)}")
    if data.empty:
        raise ValueError("Le jeu de donnees de marche est vide")
    return data


def _normalize_frame(frame: pd.DataFrame, default_ticker: str | None = None) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = frame.rename(columns=_COLUMN_ALIASES)
    if "ticker" not in frame.columns:
        if default_ticker is None:
            raise ValueError("Ajoutez une colonne ticker ou fournissez default_ticker")
        frame["ticker"] = default_ticker
    validate_market_data(frame)
    frame = frame[RAW_COLUMNS].copy()
    dates = pd.to_datetime(frame["Date"], errors="raise")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    frame["Date"] = dates.dt.normalize()
    for column in _NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["ticker"] = frame["ticker"].astype(str)
    frame = frame.dropna(subset=RAW_COLUMNS)
    if frame.empty:
        raise ValueError("Aucune ligne valide dans le jeu de donnees de marche")
    frame = frame.drop_duplicates(subset=["ticker", "Date"], keep="last")
    return frame.sort_values(["ticker", "Date"]).reset_index(drop=True)


def load_csv(path: str | Path, default_ticker: str | None = None) -> pd.DataFrame:
    return _normalize_frame(pd.read_csv(path), default_ticker=default_ticker)


def download_market_data(
    tickers: list[str],
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    unique_tickers = list(dict.fromkeys(tickers))
    if not unique_tickers:
        raise ValueError("Au moins un ticker est obligatoire")
    import yfinance as yf

    frames = []
    for ticker in unique_tickers:
        options = {"auto_adjust": True}
        if start is None and end is None:
            options["period"] = "max"
        else:
            if start is not None:
                options["start"] = start
            if end is not None:
                options["end"] = end
        history = yf.Ticker(ticker).history(**options)
        if history.empty:
            raise ValueError(f"Aucune donnee boursiere recuperee pour {ticker}")
        history = history.rename_axis("Date").reset_index()
        history["ticker"] = ticker
        frames.append(history)
    return _normalize_frame(pd.concat(frames, ignore_index=True))


def update_market_data(
    existing: pd.DataFrame | None,
    tickers: list[str],
    end: str | None = None,
) -> pd.DataFrame:
    unique_tickers = list(dict.fromkeys(tickers))
    if not unique_tickers:
        raise ValueError("Au moins un ticker est obligatoire")

    frames = []
    if existing is not None and not existing.empty:
        frames.append(existing.copy())
    for ticker in unique_tickers:
        start = None
        if existing is not None and not existing.empty:
            dates = existing.loc[existing["ticker"] == ticker, "Date"]
            if not dates.empty:
                start = dates.max().date().isoformat()
        frames.append(download_market_data([ticker], start=start, end=end))
    return _normalize_frame(pd.concat(frames, ignore_index=True))


def update_csv(
    path: str | Path,
    tickers: list[str],
    end: str | None = None,
    default_ticker: str | None = None,
) -> pd.DataFrame:
    output = Path(path)
    existing = load_csv(output, default_ticker=default_ticker) if output.exists() else None
    updated = update_market_data(existing, tickers, end=end)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    updated.to_csv(temporary, index=False)
    temporary.replace(output)
    return updated
