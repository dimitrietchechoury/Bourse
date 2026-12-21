from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).parents[1] / "app.py"


def test_app_displays_daily_signals_button():
    app = AppTest.from_file(APP_PATH).run()
    assert not app.exception
    labels = [button.label for button in app.button]
    assert "Afficher les valeurs à surveiller pour le lendemain" in labels
    assert "Mettre à jour les données et réentraîner le modèle" in labels


def test_app_has_no_manual_ticker_input():
    app = AppTest.from_file(APP_PATH).run()
    assert not app.exception
    labels = [item.label for item in app.text_input]
    assert not any("Tickers à analyser" in label for label in labels)
    assert not any("Tickers (séparés" in label for label in labels)


def test_app_displays_backend_sections():
    app = AppTest.from_file(APP_PATH).run()
    assert not app.exception
    labels = [button.label for button in app.button]
    for label in [
        "Entraîner",
        "Prédire",
        "Lancer le backtest IA",
        "Lancer le backtest tendance",
        "Actualiser les données financières",
        "Actualiser les actualités",
    ]:
        assert label in labels


def test_app_update_button(monkeypatch):
    from bourse_prediction import update as update_module

    monkeypatch.setattr(
        update_module,
        "update_model",
        lambda *args, **kwargs: {
            "model_name": "fake",
            "metrics": {"accuracy": 0.5},
        },
    )
    app = AppTest.from_file(APP_PATH).run()
    app.button[1].click().run()
    assert not app.exception
    assert any("Modèle mis à jour" in item.value for item in app.success)
