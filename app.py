from pathlib import Path

import streamlit as st

from bourse_prediction.daily import get_daily_bets
from bourse_prediction.news import load_news_csv
from bourse_prediction.universes import UNIVERSES, UNIVERSE_LABELS, resolve_tickers
from bourse_prediction.update import update_model

st.set_page_config(page_title="Bourse Prediction", page_icon="📈")
st.title("Bourse Prediction")
st.write("Affichage des valeurs boursières à surveiller pour la prochaine séance.")

model_path = st.text_input(
    "Chemin du modèle joblib",
    value="artifacts/model.joblib",
    help="Entraînez le modèle avec le même univers que celui sélectionné.",
)
tickers_text = st.text_input(
    "Tickers à analyser (séparés par des virgules, optionnel)",
    value="",
    help="Si vide, les tickers du modèle sont utilisés.",
)
news_path = st.text_input("Chemin des actualités CSV", value="data/news.csv")
universe = st.selectbox(
    "Univers d'ETF prédéfini (optionnel)",
    options=[""] + list(UNIVERSES),
    format_func=lambda value: UNIVERSE_LABELS.get(value, "Ticker libre"),
    help="Si sélectionné, cet univers remplace les tickers saisis.",
)
include_news = st.checkbox("Inclure l'actualité dans la mise à jour", value=True)


def selected_tickers():
    if universe:
        return resolve_tickers(universe=universe)
    return [ticker.strip() for ticker in tickers_text.split(",") if ticker.strip()] or None


if st.button("Afficher les valeurs à surveiller pour demain", type="primary"):
    try:
        news_data = (
            load_news_csv(news_path)
            if news_path and Path(news_path).exists()
            else None
        )
        bets = get_daily_bets(model_path, tickers=selected_tickers(), news_data=news_data)
        if bets.empty:
            st.info("Aucune valeur avec un signal de confiance d'au moins 65 % pour la prochaine séance.")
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
            )
        st.success(f"Modèle mis à jour : {artifact['model_name']}")
        st.write(f"Exactitude de validation : {artifact['metrics']['accuracy']:.1%}")
    except Exception as exc:
        st.error(f"Impossible de mettre à jour le modèle : {exc}")

st.caption("Les signaux sont indicatifs. Aucun ordre n'est placé automatiquement.")
