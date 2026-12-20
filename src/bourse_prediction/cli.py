import argparse
import json
import sys
from pathlib import Path

from bourse_prediction.data import download_market_data, load_csv
from bourse_prediction.model import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    load_model,
    predict_latest,
    save_model,
    train_model,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bourse-prediction",
        description="Prediction de la direction des valeurs boursieres a J+1",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Entrainer et validator le modele")
    train_source = train_parser.add_mutually_exclusive_group(required=True)
    train_source.add_argument("--data", help="Chemin d'un fichier CSV OHLCV")
    train_source.add_argument("--tickers", nargs="+", help="Tickers yfinance")
    train_parser.add_argument("--ticker", help="Ticker associe a un CSV sans colonne ticker")
    train_parser.add_argument("--start", help="Date de debut YYYY-MM-DD")
    train_parser.add_argument("--end", help="Date de fin exclusive YYYY-MM-DD")
    train_parser.add_argument("--output", default="artifacts/model.joblib")
    train_parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    train_parser.add_argument("--folds", type=int, default=5)

    predict_parser = subparsers.add_parser("predict", help="Produire les signaux du prochain jour")
    predict_source = predict_parser.add_mutually_exclusive_group()
    predict_source.add_argument("--data", help="Chemin d'un fichier CSV OHLCV")
    predict_source.add_argument("--tickers", nargs="+", help="Tickers yfinance")
    predict_parser.add_argument("--model", required=True, help="Chemin du modele joblib")
    predict_parser.add_argument("--ticker", help="Ticker associe a un CSV sans colonne ticker")
    predict_parser.add_argument("--start", help="Date de debut YYYY-MM-DD")
    predict_parser.add_argument("--end", help="Date de fin exclusive YYYY-MM-DD")
    predict_parser.add_argument("--output", help="Chemin du CSV de prediction")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        if args.data:
            data = load_csv(args.data, default_ticker=args.ticker)
        else:
            data = download_market_data(args.tickers, start=args.start, end=args.end)
        artifact = train_model(data, threshold=args.threshold, n_splits=args.folds)
        save_model(artifact, args.output)
        print(
            json.dumps(
                {"model": args.output, "metrics": artifact["metrics"]},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    artifact = load_model(args.model)
    if args.data:
        default_ticker = args.ticker
        if default_ticker is None and len(artifact.get("tickers", [])) == 1:
            default_ticker = artifact["tickers"][0]
        data = load_csv(args.data, default_ticker=default_ticker)
    else:
        tickers = args.tickers or artifact.get("tickers") or []
        data = download_market_data(tickers, start=args.start, end=args.end)

    predictions = predict_latest(artifact, data)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output, index=False)
        print(f"{len(predictions)} predictions ecrites dans {output}")
    else:
        predictions.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
