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


def _download_batched(yf, tickers: list[str], start: str | None, end: str | None):
    options = {
        "auto_adjust": True,
        "group_by": "ticker",
        "threads": True,
        "progress": False,
    }
    if start is None and end is None:
        options["period"] = "max"
    else:
        if start is not None:
            options["start"] = start
        if end is not None:
            options["end"] = end

    frames = []
    skipped_tickers = []
    for index in range(0, len(tickers), 100):
        batch = tickers[index:index + 100]
        data = yf.download(batch, **options)
        for ticker in batch:
            frame = None
            if isinstance(data.columns, pd.MultiIndex):
                if ticker in data.columns.get_level_values(0):
                    frame = data[ticker]
                elif ticker in data.columns.get_level_values(-1):
                    frame = data.xs(ticker, level=-1, axis=1)
            elif len(batch) == 1:
                frame = data
            if frame is None:
                continue
            frame = frame.dropna(subset=["Close", "Volume"])
            if frame.empty:
                skipped_tickers.append(ticker)
                continue
            frame = frame.rename_axis("Date").reset_index()
            frame["ticker"] = ticker
            frames.append(frame)
    if not frames:
        raise ValueError("Aucune donnee boursiere recuperee pour les tickers demandés")
    result = _normalize_frame(pd.concat(frames, ignore_index=True))
    if skipped_tickers:
        result.attrs["skipped_tickers"] = skipped_tickers
    return result


def download_market_data(
    tickers: list[str],
    start: str | None = None,
    end: str | None = None,
    skip_missing: bool = False,
) -> pd.DataFrame:
    unique_tickers = list(dict.fromkeys(tickers))
    if not unique_tickers:
        raise ValueError("Au moins un ticker est obligatoire")
    import yfinance as yf

    if skip_missing and len(unique_tickers) > 20:
        return _download_batched(yf, unique_tickers, start, end)

    frames = []
    skipped_tickers = []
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
            if skip_missing:
                skipped_tickers.append(ticker)
                continue
            raise ValueError(f"Aucune donnee boursiere recuperee pour {ticker}")
        history = history.rename_axis("Date").reset_index()
        history["ticker"] = ticker
        frames.append(history)
    if not frames:
        raise ValueError("Aucune donnee boursiere recuperee pour les tickers demandés")
    result = _normalize_frame(pd.concat(frames, ignore_index=True))
    if skipped_tickers:
        result.attrs["skipped_tickers"] = skipped_tickers
    return result


def update_market_data(
    existing: pd.DataFrame | None,
    tickers: list[str],
    end: str | None = None,
    skip_missing: bool = False,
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
        try:
            if skip_missing:
                frames.append(
                    download_market_data(
                        [ticker], start=start, end=end, skip_missing=True
                    )
                )
            else:
                frames.append(download_market_data([ticker], start=start, end=end))
        except ValueError:
            if not skip_missing:
                raise
    if not frames:
        raise ValueError("Aucune donnee boursiere recuperee pour les tickers demandés")
    return _normalize_frame(pd.concat(frames, ignore_index=True))


def update_csv(
    path: str | Path,
    tickers: list[str],
    end: str | None = None,
    default_ticker: str | None = None,
    skip_missing: bool = False,
) -> pd.DataFrame:
    output = Path(path)
    existing = load_csv(output, default_ticker=default_ticker) if output.exists() else None
    updated = update_market_data(
        existing, tickers, end=end, skip_missing=skip_missing
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.name}.tmp")
    updated.to_csv(temporary, index=False)
    temporary.replace(output)
    return updated
