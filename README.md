# Bourse Prediction

Outil Python de prediction de la direction des valeurs boursieres a J+1 avec scikit-learn.

> Cet outil est destine a l'aide a l'analyse et a la recherche. Le seuil de 75 % correspond a une probabilite estimee par le modele, pas a une garantie de 75 % de predictions correctes. Aucune performance financière n'est promise.

## Fonctionnalités

- Recuperation de plusieurs tickers avec `yfinance`, ou import d'un fichier CSV.
- Calcul de 23 features a partir des donnees OHLCV : rendements, volatilites, moyennes mobiles, MACD, RSI, Bandes de Bollinger, volumes et calendrier.
- Entrainement d'une regression logistique avec validation chronologique *walk-forward*.
- Signaux `hausse`, `baisse` ou `neutre` selon un seuil de probabilite configurable, fixé a 0,75 par defaut.
- Sauvegarde du modele, des metriques de validation et des tickers dans un fichier `joblib`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Entrainement

Avec `yfinance` :

```bash
bourse-prediction train \
  --tickers AAPL MSFT SAN.PA \
  --start 2015-01-01 \
  --output artifacts/model.joblib
```

Avec un CSV :

```bash
bourse-prediction train \
  --data prices.csv \
  --output artifacts/model.joblib
```

Le CSV doit contenir les colonnes `Date`, `Open`, `High`, `Low`, `Close` et `Volume`. Ajoutez une colonne `ticker` pour plusieurs valeurs. Pour un CSV sans colonne `ticker`, utilisez `--ticker AAPL`. Des prix OHLCV ajustés sont recommandés.

Exemple de CSV :

```csv
Date,ticker,Open,High,Low,Close,Volume
2024-01-02,AAPL,185.92,186.51,184.78,186.15,82488600
2024-01-03,AAPL,186.20,187.10,185.80,186.85,61113400
```

## Prediction

Avec `yfinance`, en utilisant les tickers du modele ou une liste fournie :

```bash
bourse-prediction predict \
  --model artifacts/model.joblib \
  --tickers AAPL MSFT SAN.PA \
  --output predictions.csv
```

Avec un CSV :

```bash
bourse-prediction predict \
  --model artifacts/model.joblib \
  --data prices.csv \
  --output predictions.csv
```

La sortie contient la date de reference, le ticker, le signal, la confiance et les probabilites de hausse et de baisse. Le signal concerne la prochaine seance de marche :

- `hausse` si `probability_hausse >= 0,75` ;
- `baisse` si `probability_baisse >= 0,75` ;
- `neutre` sinon.

## Validation

Le modele produit des metriques sur des predictions hors echantillon : exactitude globale, exactitude équilibrée, perte logarithmique, score de Brier, couverture des signaux confiants et exactitude parmi ces signaux. Voir [docs/MODEL.md](docs/MODEL.md) pour la methode et les limites.

## Tests

```bash
.venv/bin/python -m pytest -q
```
