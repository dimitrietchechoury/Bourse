import streamlit as st

from bourse_prediction.daily import get_daily_bets

st.set_page_config(page_title="Bourse Prediction", page_icon="📈")
st.title("Bourse Prediction")
st.write("Affichage des valeurs boursières à surveiller pour la prochaine séance.")

model_path = st.text_input("Chemin du modèle joblib", value="artifacts/model.joblib")
tickers_text = st.text_input(
    "Tickers à analyser (séparés par des virgules, optionnel)",
    value="",
    help="Si vide, les tickers du modèle sont utilisés.",
)

if st.button("Afficher les valeurs boursières du jour", type="primary"):
    try:
        tickers = [ticker.strip() for ticker in tickers_text.split(",") if ticker.strip()] or None
        bets = get_daily_bets(model_path, tickers=tickers)
        if bets.empty:
            st.info("Aucune valeur avec un signal de confiance d'au moins 75 % pour aujourd'hui.")
        else:
            st.subheader("Valeurs à surveiller aujourd'hui")
            st.dataframe(bets, use_container_width=True, hide_index=True)
            st.download_button(
                "Télécharger les signaux CSV",
                bets.to_csv(index=False),
                file_name="signaux_du_jour.csv",
                mime="text/csv",
            )
    except Exception as exc:
        st.error(f"Impossible d'afficher les signaux : {exc}")

st.caption("Les signaux sont indicatifs. Aucun ordre n'est placé automatiquement.")
