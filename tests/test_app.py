from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_displays_daily_signals_button():
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(app_path).run()
    assert not app.exception
    labels = [button.label for button in app.button]
    assert "Afficher les valeurs à surveiller pour demain" in labels
