import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd
import streamlit as st

from bourse_prediction.backtest import DEFAULT_STOP_LOSS_RETURN, DEFAULT_TAKE_PROFIT_RETURN
from bourse_prediction.cli import main as cli_main
from bourse_prediction.daily import get_daily_bets
from bourse_prediction.data import default_training_start
from bourse_prediction.features import DEFAULT_HORIZON_SESSIONS, DEFAULT_TARGET_RETURN
from bourse_prediction.model import DEFAULT_CONFIDENCE_THRESHOLD, MODEL_NAMES
from bourse_prediction.news import load_news_csv
from bourse_prediction.universes import DEFAULT_UNIVERSE, UNIVERSES, UNIVERSE_LABELS, resolve_tickers
from bourse_prediction.update import update_model

st.set_page_config(page_title="Bourse Prediction", page_icon="📈")
st.title("Bourse Prediction")
st.write("Affichage des valeurs boursières à surveiller pour la prochaine séance.")

model_path = st.text_input(
    "Chemin du modèle joblib",
    value="artifacts/model.joblib",
    help="Entraînez le modèle avec le même univers que celui sélectionné.",
)
news_path = st.text_input("Chemin des actualités CSV", value="data/news.csv")
universe = st.selectbox(
    "Univers d'ETF prédéfini",
    options=list(UNIVERSES),
    index=list(UNIVERSES).index(DEFAULT_UNIVERSE),
    format_func=lambda value: UNIVERSE_LABELS.get(value, value),
)
include_news = st.checkbox("Inclure l'actualité dans la mise à jour", value=True)
include_general_news = st.checkbox(
    "Collecter aussi l'actualité générale RSS (finance, économie, politique)",
    value=True,
)
st.caption(
    "Entraînement par défaut : rendement estimé de plus de 1,75 % au lendemain, probabilité strictement supérieure à 70 % pour dépasser 1,75 %, univers mondial liquide de 437 titres."
)


def selected_tickers():
    return resolve_tickers(universe=universe)


def run_cli(args):
    buffer = io.StringIO()
    try:
        with redirect_stdout(buffer):
            cli_main(args)
    except SystemExit as exc:
        raise ValueError(f"Commande invalide (code {exc.code})") from exc
    return buffer.getvalue()


def show_json_output(output):
    try:
        st.json(json.loads(output))
    except json.JSONDecodeError:
        st.code(output)


def source_args(key):
    source = st.radio(
        "Source de données",
        ["Univers", "CSV"],
        key=f"{key}_source",
        horizontal=True,
    )
    if source == "Univers":
        value = st.selectbox(
            "Univers",
            list(UNIVERSES),
            index=list(UNIVERSES).index(DEFAULT_UNIVERSE),
            key=f"{key}_universe",
        )
        return ["--universe", value]
    path = st.text_input("Chemin du CSV", key=f"{key}_csv")
    ticker = st.text_input("Ticker par défaut (optionnel)", key=f"{key}_ticker")
    args = ["--data", path]
    if ticker:
        args += ["--ticker", ticker]
    return args


def common_args(key, default_start=None):
    start = st.text_input(
        "Date de début (optionnelle)",
        value=default_start or "",
        key=f"{key}_start",
        help="Cinq ans par défaut pour l'entraînement.",
    )
    end = st.text_input("Date de fin (optionnelle)", key=f"{key}_end")
    args = []
    if start:
        args += ["--start", start]
    if end:
        args += ["--end", end]
    return args


def refresh_args(key):
    value = st.checkbox(
        "Actualiser les données financières",
        value=True,
        key=f"{key}_refresh",
    )
    return ["--refresh" if value else "--no-refresh"]


def news_args(key):
    path = st.text_input(
        "Chemin des actualités CSV",
        value="data/news.csv",
        key=f"{key}_news",
    )
    refresh = st.checkbox(
        "Actualiser les actualités",
        value=True,
        key=f"{key}_news_refresh",
    )
    general = st.checkbox(
        "Inclure les flux RSS généraux dans l'entraînement",
        value=True,
        key=f"{key}_general_news",
    )
    return [
        "--news-data",
        path,
        "--news-refresh" if refresh else "--no-news-refresh",
        "--general-news" if general else "--no-general-news",
    ]


if st.button("Afficher les valeurs à surveiller pour le lendemain", type="primary"):
    try:
        news_data = (
            load_news_csv(news_path)
            if news_path and Path(news_path).exists()
            else None
        )
        bets = get_daily_bets(
            model_path,
            tickers=selected_tickers(),
            news_data=news_data,
            skip_missing=universe == "global_liquid",
        )
        if bets.empty:
            st.info(
                "Aucune valeur ne remplit les deux conditions pour le lendemain : "
                "rendement estimé supérieur à 1,75 % et probabilité strictement supérieure à 70 %."
            )
        else:
            st.subheader("Valeurs à surveiller pour la prochaine séance")
            st.dataframe(bets, width="stretch", hide_index=True)
            st.download_button(
                "Télécharger les signaux CSV",
                bets.to_csv(index=False),
                file_name="signaux_du_jour.csv",
                mime="text/csv",
            )
    except Exception as exc:
        st.error(f"Impossible d'afficher les signaux : {exc}")

if st.button("Mettre à jour les données et réentraîner le modèle"):
    try:
        with st.spinner("Mise à jour en cours..."):
            artifact = update_model(
                model_path,
                tickers=selected_tickers(),
                news_path=news_path if include_news else None,
                include_news=include_news,
                include_general_news=include_general_news,
                skip_missing=universe == "global_liquid",
            )
        st.success(f"Modèle mis à jour : {artifact['model_name']}")
        st.write(f"Exactitude de validation : {artifact['metrics']['accuracy']:.1%}")
    except Exception as exc:
        st.error(f"Impossible de mettre à jour le modèle : {exc}")

st.divider()
st.subheader("Interface backend")
backend_tabs = st.tabs(
    ["Entraîner", "Prédiction", "Backtest IA", "Backtest tendance", "Données", "Actualités"]
)

with backend_tabs[0]:
    with st.form("train_form"):
        args = ["train"] + source_args("train") + common_args(
            "train", default_start=default_training_start()
        )
        output = st.text_input("Modèle de sortie", value="artifacts/model.joblib", key="train_output")
        threshold = st.number_input("Seuil de confiance", min_value=0.5, max_value=0.99, value=DEFAULT_CONFIDENCE_THRESHOLD, step=0.05, key="train_threshold")
        folds = st.number_input("Nombre de folds", min_value=2, value=5, step=1, key="train_folds")
        horizon = st.number_input(
            "Horizon (séances)", min_value=1, value=DEFAULT_HORIZON_SESSIONS, step=1, key="train_horizon"
        )
        target_return_pct = st.number_input(
            "Rendement cible et estimé minimal (%)",
            min_value=0.0,
            value=DEFAULT_TARGET_RETURN * 100,
            step=0.5,
            key="train_target_return",
        )
        models = st.multiselect("Modèles", list(MODEL_NAMES), default=list(MODEL_NAMES), key="train_models")
        args += ["--output", output, "--threshold", str(threshold), "--folds", str(folds), "--horizon-sessions", str(horizon), "--target-return", str(target_return_pct / 100), "--models", *models]
        args += refresh_args("train") + news_args("train")
        submitted = st.form_submit_button("Entraîner")
    if submitted:
        try:
            with st.spinner("Entraînement en cours..."):
                output_text = run_cli(args)
            show_json_output(output_text)
        except Exception as exc:
            st.error(f"Erreur d'entraînement : {exc}")

with backend_tabs[1]:
    with st.form("predict_form"):
        args = ["predict"] + source_args("predict") + common_args("predict")
        predict_model = st.text_input("Modèle joblib", value=model_path, key="predict_model")
        predict_output = st.text_input("CSV de sortie (optionnel)", key="predict_output")
        args += ["--model", predict_model]
        if predict_output:
            args += ["--output", predict_output]
        args += refresh_args("predict") + news_args("predict")
        submitted = st.form_submit_button("Prédire")
    if submitted:
        try:
            with st.spinner("Prédiction en cours..."):
                output_text = run_cli(args)
            if predict_output:
                frame = pd.read_csv(predict_output)
            else:
                frame = pd.read_csv(io.StringIO(output_text))
            st.dataframe(frame, width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"Erreur de prédiction : {exc}")

with backend_tabs[2]:
    with st.form("backtest_ml_form"):
        args = ["backtest", "--strategy", "ml"] + source_args("backtest_ml") + common_args("backtest_ml")
        output_dir = st.text_input("Dossier de sortie", value="artifacts/backtest", key="backtest_ml_output")
        capital = st.number_input("Capital virtuel", min_value=1.0, value=1000.0, step=100.0, key="backtest_ml_capital")
        mode = st.selectbox("Mode", ["long", "long-short"], key="backtest_ml_mode")
        threshold = st.number_input("Seuil de confiance", min_value=0.5, max_value=0.99, value=DEFAULT_CONFIDENCE_THRESHOLD, step=0.05, key="backtest_ml_threshold")
        folds = st.number_input("Nombre de folds", min_value=2, value=5, step=1, key="backtest_ml_folds")
        horizon = st.number_input(
            "Horizon (séances)", min_value=1, value=DEFAULT_HORIZON_SESSIONS, step=1, key="backtest_ml_horizon"
        )
        target_return_pct = st.number_input(
            "Rendement cible et estimé minimal (%)",
            min_value=0.0,
            value=DEFAULT_TARGET_RETURN * 100,
            step=0.5,
            key="backtest_ml_target_return",
        )
        atr_multiple = st.number_input(
            "Multiple ATR du stop suiveur", min_value=0.1, value=2.0, step=0.1, key="backtest_ml_atr"
        )
        take_profit_pct = st.number_input(
            "Prise de profit (%)",
            min_value=0.0,
            value=DEFAULT_TAKE_PROFIT_RETURN * 100,
            step=0.5,
            key="backtest_ml_take_profit",
        )
        stop_loss_pct = st.number_input(
            "Stop loss (%)",
            min_value=0.0,
            value=DEFAULT_STOP_LOSS_RETURN * 100,
            step=0.5,
            key="backtest_ml_stop_loss",
        )
        models = st.multiselect("Modèles", list(MODEL_NAMES), default=list(MODEL_NAMES), key="backtest_ml_models")
        args += [
            "--output-dir", output_dir,
            "--capital", str(capital),
            "--mode", mode,
            "--threshold", str(threshold),
            "--folds", str(folds),
            "--horizon-sessions", str(horizon),
            "--target-return", str(target_return_pct / 100),
            "--atr-multiple", str(atr_multiple),
            "--take-profit", str(take_profit_pct / 100),
            "--stop-loss", str(stop_loss_pct / 100),
            "--models", *models,
        ]
        args += refresh_args("backtest_ml") + news_args("backtest_ml")
        submitted = st.form_submit_button("Lancer le backtest IA")
    if submitted:
        try:
            with st.spinner("Backtest en cours..."):
                output_text = run_cli(args)
            show_json_output(output_text)
        except Exception as exc:
            st.error(f"Erreur de backtest IA : {exc}")

with backend_tabs[3]:
    with st.form("backtest_trend_form"):
        args = ["backtest", "--strategy", "trend", "--mode", "long"] + source_args("backtest_trend") + common_args("backtest_trend")
        output_dir = st.text_input("Dossier de sortie", value="artifacts/backtest-trend", key="backtest_trend_output")
        capital = st.number_input("Capital virtuel", min_value=1.0, value=1000.0, step=100.0, key="backtest_trend_capital")
        risk = st.number_input("Risque par trade", min_value=0.001, max_value=1.0, value=0.005, step=0.001, key="backtest_trend_risk")
        max_position = st.number_input("Maximum par position", min_value=0.01, max_value=1.0, value=0.20, step=0.01, key="backtest_trend_max_position")
        max_invested = st.number_input("Maximum investi", min_value=0.01, max_value=1.0, value=0.60, step=0.01, key="backtest_trend_max_invested")
        atr_multiple = st.number_input("Multiple ATR", min_value=0.1, value=2.0, step=0.1, key="backtest_trend_atr")
        fees = st.number_input("Frais par exécution", min_value=0.0, value=0.001, step=0.001, key="backtest_trend_fees")
        slippage = st.number_input("Slippage par exécution", min_value=0.0, value=0.001, step=0.001, key="backtest_trend_slippage")
        min_price = st.number_input("Prix minimal", min_value=0.0, value=5.0, step=1.0, key="backtest_trend_min_price")
        min_volume = st.number_input("Volume moyen minimal", min_value=0.0, value=20_000_000.0, step=1_000_000.0, key="backtest_trend_min_volume")
        args += [
            "--output-dir", output_dir,
            "--capital", str(capital),
            "--risk", str(risk),
            "--max-position", str(max_position),
            "--max-invested", str(max_invested),
            "--atr-multiple", str(atr_multiple),
            "--fees", str(fees),
            "--slippage", str(slippage),
            "--min-price", str(min_price),
            "--min-dollar-volume", str(min_volume),
        ]
        args += refresh_args("backtest_trend")
        submitted = st.form_submit_button("Lancer le backtest tendance")
    if submitted:
        try:
            with st.spinner("Backtest tendance en cours..."):
                output_text = run_cli(args)
            show_json_output(output_text)
        except Exception as exc:
            st.error(f"Erreur de backtest tendance : {exc}")

with backend_tabs[4]:
    with st.form("data_form"):
        data_path = st.text_input("CSV financier", value="data/market_data.csv", key="data_path")
        data_universe = st.selectbox(
            "Univers",
            list(UNIVERSES),
            index=list(UNIVERSES).index(DEFAULT_UNIVERSE),
            key="data_universe",
        )
        data_ticker = st.text_input("Ticker par défaut (optionnel)", key="data_ticker")
        data_end = st.text_input("Date de fin (optionnelle)", key="data_end")
        submitted = st.form_submit_button("Actualiser les données financières")
    if submitted:
        try:
            args = ["update", "--data", data_path]
            args += ["--universe", data_universe]
            if data_ticker:
                args += ["--ticker", data_ticker]
            if data_end:
                args += ["--end", data_end]
            with st.spinner("Actualisation en cours..."):
                output_text = run_cli(args)
            show_json_output(output_text)
        except Exception as exc:
            st.error(f"Erreur de mise à jour des données : {exc}")

with backend_tabs[5]:
    st.write(
        "Les articles des tickers et les flux généraux finance, économie et politique "
        "alimentent les features d'actualité du même modèle que les données boursières."
    )
    with st.form("news_form"):
        news_csv = st.text_input("CSV d'actualités", value="data/news.csv", key="news_csv")
        news_universe = st.selectbox(
            "Univers",
            list(UNIVERSES),
            index=list(UNIVERSES).index(DEFAULT_UNIVERSE),
            key="news_universe",
        )
        general_news = st.checkbox(
            "Collecter les actualités générales finance, économie et politique",
            value=True,
            key="news_general",
        )
        submitted = st.form_submit_button("Actualiser les actualités")
    if submitted:
        try:
            args = ["news-update", "--data", news_csv]
            args += ["--universe", news_universe]
            args += ["--general-news" if general_news else "--no-general-news"]
            with st.spinner("Collecte des actualités en cours..."):
                output_text = run_cli(args)
            show_json_output(output_text)
        except Exception as exc:
            st.error(f"Erreur de collecte des actualités : {exc}")

st.caption(
    "Les signaux et les ventes automatiques sont simulés dans le portefeuille virtuel. "
    "Aucun ordre réel n'est placé."
)
