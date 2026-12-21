import argparse
import json
import sys
from pathlib import Path

from bourse_prediction.backtest import (
    DEFAULT_STOP_LOSS_RETURN,
    DEFAULT_TAKE_PROFIT_RETURN,
    run_backtest,
    save_backtest,
)
from bourse_prediction.data import (
    default_training_start,
    download_market_data,
    filter_market_data_by_date,
    load_csv,
    update_csv,
)
from bourse_prediction.features import DEFAULT_HORIZON_SESSIONS, DEFAULT_TARGET_RETURN
from bourse_prediction.model import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    MODEL_NAMES,
    load_model,
    predict_latest,
    save_model,
    train_best_model,
)
from bourse_prediction.news import (
    add_news_features,
    load_news_csv,
    update_news_csv,
)
from bourse_prediction.strategy import (
    TrendStrategyConfig,
    save_trend_backtest,
    trend_backtest,
)
from bourse_prediction.universes import UNIVERSES, resolve_tickers


def _add_news_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--news-data", help="Chemin du CSV d'actualités")
    parser.add_argument(
        "--news-refresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Actualise le CSV d'actualités avant utilisation",
    )
    parser.add_argument(
        "--general-news",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collecte aussi les flux RSS finance, économie et politique",
    )


def _add_horizon_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--horizon-sessions",
        type=int,
        default=DEFAULT_HORIZON_SESSIONS,
        help="Horizon de prediction en seances de bourse (5 par defaut)",
    )


def _add_target_return_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--target-return",
        type=float,
        default=DEFAULT_TARGET_RETURN,
        help="Rendement minimal vise pour le signal hausse (0,0175 = 1,75 %)",
    )


def _load_news_data(
    path: str | None,
    refresh: bool,
    tickers: list[str],
    include_general: bool = True,
):
    if not path:
        return None
    if refresh:
        return update_news_csv(path, tickers, include_general=include_general)
    return load_news_csv(path)


def _artifact_needs_news(artifact: dict) -> bool:
    return any(
        column.startswith("news_") for column in artifact.get("feature_columns", [])
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bourse-prediction",
        description=(
            "Prediction d'une hausse de plus de 1,75 % au lendemain avec rendement estime "
            "superieur a 1,75 % et probabilite strictement superieure a 70 %"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Comparer les modeles et entrainer le meilleur")
    train_source = train_parser.add_mutually_exclusive_group(required=True)
    train_source.add_argument("--data", help="Chemin d'un fichier CSV OHLCV")
    train_source.add_argument("--tickers", nargs="+", help="Tickers yfinance")
    train_source.add_argument("--universe", choices=list(UNIVERSES), help="Univers d'ETF prédéfini")
    train_parser.add_argument("--ticker", help="Ticker associe a un CSV sans colonne ticker")
    train_parser.add_argument("--start", help="Date de debut YYYY-MM-DD")
    train_parser.add_argument("--end", help="Date de fin exclusive YYYY-MM-DD")
    train_parser.add_argument("--output", default="artifacts/model.joblib")
    train_parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    train_parser.add_argument("--folds", type=int, default=5)
    train_parser.add_argument("--models", nargs="+", choices=list(MODEL_NAMES))
    train_parser.add_argument(
        "--refresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Actualise le CSV avant l'entrainement",
    )

    predict_parser = subparsers.add_parser("predict", help="Produire les signaux a l'horizon du modele")
    predict_source = predict_parser.add_mutually_exclusive_group()
    predict_source.add_argument("--data", help="Chemin d'un fichier CSV OHLCV")
    predict_source.add_argument("--tickers", nargs="+", help="Tickers yfinance")
    predict_source.add_argument("--universe", choices=list(UNIVERSES), help="Univers d'ETF prédéfini")
    predict_parser.add_argument("--model", required=True, help="Chemin du modele joblib")
    predict_parser.add_argument("--ticker", help="Ticker associe a un CSV sans colonne ticker")
    predict_parser.add_argument("--start", help="Date de debut YYYY-MM-DD")
    predict_parser.add_argument("--end", help="Date de fin exclusive YYYY-MM-DD")
    predict_parser.add_argument("--output", help="Chemin du CSV de prediction")
    predict_parser.add_argument(
        "--refresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Actualise le CSV avant la prediction",
    )

    update_parser = subparsers.add_parser("update", help="Actualise un CSV de donnees boursieres")
    update_parser.add_argument("--data", required=True, help="Chemin du CSV a actualiser")
    update_parser.add_argument("--tickers", nargs="+", help="Tickers yfinance")
    update_parser.add_argument("--universe", choices=list(UNIVERSES), help="Univers d'ETF prédéfini")
    update_parser.add_argument("--ticker", help="Ticker associe a un CSV sans colonne ticker")
    update_parser.add_argument("--end", help="Date de fin exclusive YYYY-MM-DD")

    backtest_parser = subparsers.add_parser("backtest", help="Tester un portefeuille virtuel")
    backtest_source = backtest_parser.add_mutually_exclusive_group(required=True)
    backtest_source.add_argument("--data", help="Chemin d'un fichier CSV OHLCV")
    backtest_source.add_argument("--tickers", nargs="+", help="Tickers yfinance")
    backtest_source.add_argument("--universe", choices=list(UNIVERSES), help="Univers d'ETF prédéfini")
    backtest_parser.add_argument("--ticker", help="Ticker associe a un CSV sans colonne ticker")
    backtest_parser.add_argument("--start", help="Date de debut YYYY-MM-DD")
    backtest_parser.add_argument("--end", help="Date de fin exclusive YYYY-MM-DD")
    backtest_parser.add_argument("--output-dir", default="artifacts/backtest")
    backtest_parser.add_argument("--capital", type=float, default=1000.0)
    backtest_parser.add_argument("--mode", choices=["long", "long-short"], default="long")
    backtest_parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    backtest_parser.add_argument("--folds", type=int, default=5)
    backtest_parser.add_argument("--models", nargs="+", choices=list(MODEL_NAMES))
    backtest_parser.add_argument("--strategy", choices=["ml", "trend"], default="ml")
    backtest_parser.add_argument("--risk", type=float, default=0.005)
    backtest_parser.add_argument("--max-position", type=float, default=0.20)
    backtest_parser.add_argument("--max-invested", type=float, default=0.60)
    backtest_parser.add_argument("--atr-multiple", type=float, default=2.0)
    backtest_parser.add_argument(
        "--take-profit",
        type=float,
        default=DEFAULT_TAKE_PROFIT_RETURN,
        help="Gain de prise de profit (0,015 = 1,5 % ; 0 desactive)",
    )
    backtest_parser.add_argument(
        "--stop-loss",
        type=float,
        default=DEFAULT_STOP_LOSS_RETURN,
        help="Perte maximale avant vente (0,02 = 2 % ; 0 desactive)",
    )
    backtest_parser.add_argument("--fees", type=float, default=0.001)
    backtest_parser.add_argument("--slippage", type=float, default=0.001)
    backtest_parser.add_argument("--min-price", type=float, default=5.0)
    backtest_parser.add_argument("--min-dollar-volume", type=float, default=20_000_000.0)
    backtest_parser.add_argument(
        "--refresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Actualise le CSV avant le backtest",
    )

    news_parser = subparsers.add_parser(
        "news-update", help="Collecte quotidienne des actualités"
    )
    news_parser.add_argument("--data", required=True, help="Chemin du CSV d'actualités")
    news_parser.add_argument("--tickers", nargs="+", help="Tickers yfinance")
    news_parser.add_argument("--universe", choices=list(UNIVERSES), help="Univers d'ETF prédéfini")
    news_parser.add_argument(
        "--general-news",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collecte aussi les flux RSS finance, économie et politique",
    )

    _add_horizon_argument(train_parser)
    _add_horizon_argument(backtest_parser)
    _add_target_return_argument(train_parser)
    _add_target_return_argument(backtest_parser)
    _add_news_arguments(train_parser)
    _add_news_arguments(predict_parser)
    _add_news_arguments(backtest_parser)
    return parser


def _load_csv_data(
    path: str,
    default_ticker: str | None,
    refresh: bool,
    start: str | None = None,
    end: str | None = None,
    skip_missing: bool = False,
):
    data = load_csv(path, default_ticker=default_ticker)
    if refresh:
        tickers = data["ticker"].unique().tolist()
        if skip_missing:
            data = update_csv(
                path,
                tickers,
                end=end,
                default_ticker=default_ticker,
                skip_missing=True,
            )
        elif end is None:
            data = update_csv(path, tickers, default_ticker=default_ticker)
        else:
            data = update_csv(path, tickers, end=end, default_ticker=default_ticker)
    return filter_market_data_by_date(data, start=start, end=end)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "news-update":
        path = Path(args.data)
        tickers = resolve_tickers(args.tickers, args.universe)
        if tickers is None:
            if path.exists():
                tickers = [
                    ticker
                    for ticker in load_news_csv(path)["ticker"].unique().tolist()
                    if ticker != "ALL"
                ]
            elif not args.general_news:
                parser.error(
                    "--tickers est requis si le CSV d'actualités n'existe pas"
                )
            else:
                tickers = []
        updated = update_news_csv(
            path, tickers, include_general=args.general_news
        )
        print(
            json.dumps(
                {
                    "data": str(path),
                    "rows": int(len(updated)),
                    "tickers": sorted(updated["ticker"].unique().tolist()),
                    "last_date": updated["Date"].max().date().isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "update":
        path = Path(args.data)
        tickers = resolve_tickers(args.tickers, args.universe)
        if tickers is None:
            if not path.exists():
                parser.error("--tickers est requis si le CSV n'existe pas")
            tickers = load_csv(path, default_ticker=args.ticker)["ticker"].unique().tolist()
        if args.universe == "global_liquid":
            updated = update_csv(
                path,
                tickers,
                end=args.end,
                default_ticker=args.ticker,
                skip_missing=True,
            )
        else:
            updated = update_csv(path, tickers, end=args.end, default_ticker=args.ticker)
        print(
            json.dumps(
                {
                    "data": str(path),
                    "rows": int(len(updated)),
                    "tickers": sorted(updated["ticker"].unique().tolist()),
                    "last_date": updated["Date"].max().date().isoformat(),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        training_start = args.start or default_training_start()
        if args.data:
            data = _load_csv_data(
                args.data,
                args.ticker,
                args.refresh,
                start=training_start,
                end=args.end,
                skip_missing=args.universe == "global_liquid",
            )
        else:
            data = download_market_data(
                resolve_tickers(args.tickers, args.universe),
                start=training_start,
                end=args.end,
                skip_missing=args.universe == "global_liquid",
            )
        news_path = args.news_data or (None if args.data else "data/news.csv")
        news_data = _load_news_data(
            news_path,
            args.news_refresh,
            data["ticker"].unique().tolist(),
            include_general=args.general_news,
        )
        news_history_start = None
        news_history_warning = None
        if news_data is not None:
            if not news_data.empty:
                news_history_start = news_data["Date"].min().date().isoformat()
                if news_history_start > training_start:
                    news_history_warning = (
                        "L'historique des actualites ne couvre pas toute la periode "
                        "d'entrainement demandee."
                    )
            data = add_news_features(data, news_data)
        artifact = train_best_model(
            data,
            threshold=args.threshold,
            n_splits=args.folds,
            model_names=args.models,
            horizon_sessions=args.horizon_sessions,
            target_return=args.target_return,
        )
        save_model(artifact, args.output)
        print(
            json.dumps(
                {
                    "model": args.output,
                    "selected_model": artifact["model_name"],
                    "selected_regression_model": artifact.get("regression_model_name"),
                    "requested_start": training_start,
                    "training_start": artifact["training_start"],
                    "feature_count": len(artifact["feature_columns"]),
                    "news_history_start": news_history_start,
                    "news_history_warning": news_history_warning,
                    "model_comparison": artifact["model_comparison"],
                    "metrics": artifact["metrics"],
                    "regression_metrics": artifact.get("regression_metrics", {}),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "backtest":
        backtest_start = args.start or (
            default_training_start() if args.universe == "global_liquid" else None
        )
        if args.data:
            data = _load_csv_data(
                args.data,
                args.ticker,
                args.refresh,
                start=backtest_start,
                end=args.end,
                skip_missing=args.universe == "global_liquid",
            )
        else:
            data = download_market_data(
                resolve_tickers(args.tickers, args.universe),
                start=backtest_start,
                end=args.end,
                skip_missing=args.universe == "global_liquid",
            )

        if args.strategy == "trend":
            config = TrendStrategyConfig(
                risk_fraction=args.risk,
                max_position_fraction=args.max_position,
                max_invested_fraction=args.max_invested,
                atr_multiple=args.atr_multiple,
                fee_rate=args.fees,
                slippage_rate=args.slippage,
                min_price=args.min_price,
                min_avg_dollar_volume=args.min_dollar_volume,
            )
            daily, trades, summary = trend_backtest(
                data,
                initial_capital=args.capital,
                config=config,
            )
            save_trend_backtest(args.output_dir, daily, trades, summary)
        else:
            news_data = _load_news_data(
                args.news_data,
                args.news_refresh,
                data["ticker"].unique().tolist(),
                include_general=args.general_news,
            )
            if news_data is not None:
                data = add_news_features(data, news_data)
            predictions, daily, trades, summary = run_backtest(
                data,
                initial_capital=args.capital,
                mode=args.mode,
                threshold=args.threshold,
                n_splits=args.folds,
                model_names=args.models,
                horizon_sessions=args.horizon_sessions,
                target_return=args.target_return,
                atr_multiple=args.atr_multiple,
                fee_rate=args.fees,
                slippage_rate=args.slippage,
                max_position_fraction=args.max_position,
                max_invested_fraction=args.max_invested,
                take_profit_return=args.take_profit,
                stop_loss_return=args.stop_loss,
                return_trades=True,
            )
            save_backtest(args.output_dir, predictions, daily, summary, trades=trades)
        print(
            json.dumps(
                {
                    "output_dir": args.output_dir,
                    "strategy": args.strategy,
                    "summary": summary,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    prediction_start = args.start or (
        default_training_start() if args.universe == "global_liquid" else None
    )
    artifact = load_model(args.model)
    if args.data:
        default_ticker = args.ticker
        if default_ticker is None and len(artifact.get("tickers", [])) == 1:
            default_ticker = artifact["tickers"][0]
        data = _load_csv_data(
            args.data,
            default_ticker,
            args.refresh,
            start=prediction_start,
            end=args.end,
            skip_missing=args.universe == "global_liquid",
        )
    else:
        tickers = resolve_tickers(args.tickers, args.universe) or artifact.get("tickers") or []
        data = download_market_data(
            tickers,
            start=prediction_start,
            end=args.end,
            skip_missing=args.universe == "global_liquid",
        )

    if _artifact_needs_news(artifact) and not args.news_data:
        parser.error("Ce modèle utilise l'actualité ; fournissez --news-data")
    news_data = _load_news_data(
        args.news_data,
        args.news_refresh,
        data["ticker"].unique().tolist(),
        include_general=args.general_news,
    )
    if news_data is not None:
        data = add_news_features(data, news_data)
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
