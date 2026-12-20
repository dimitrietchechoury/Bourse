# Bourse Prediction

Projet Python de prediction de la direction des valeurs boursieres a J+1 avec scikit-learn.

> Cet outil est destine a l'aide a l'analyse et a la recherche. Il ne garantit ni la exactitude de ses predictions ni de performances financieres. Les resultats doivent etre validates sur des donnees hors echantillon avant tout usage.

## Structure

- `src/bourse_prediction/` : package Python
- `tests/` : tests automatises
- `docs/MODEL.md` : approche du modele et validation

## Developpement

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
