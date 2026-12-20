# Bourse Prediction

Outil Python de prediction de la direction des valeurs boursieres a J+1 avec scikit-learn.

> Cet outil est destine a l'aide a l'analyse et a la recherche. Le seuil de 75 % correspond a une probabilite estimee par le modele, pas a une garantie de 75 % de predictions correctes. Aucune performance financière n'est promise.

## Fonctionnalités

- Recuperation de plusieurs tickers avec `yfinance`, ou import d'un fichier CSV.
- Mise a jour quotidienne des donnees, sans doublons, et actualisation automatique des CSV avant chaque utilisation.
- Calcul de 23 features a partir des donnees OHLCV : rendements, volatilites, moyennes mobiles, MACD, RSI, Bandes de Bollinger, volumes et calendrier.
- Entrainement d'une regression logistique avec validation chronologique *walk-forward*.
- Signaux `hausse`, `baisse` ou `neutre` selon un seuil de probabilite configurable, fixé a 0,75 par defaut.
- Backtest d'un portefeuille virtuel de 1 000 € en mode long-only ou long-short.
- Sauvegarde du modele, des metriques de validation et des tickers dans un fichier `joblib`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Mise à jour quotidienne des données

Actualisez un CSV avec les dernières données disponibles :

```bash
bourse-prediction update \
  --data data/market_data.csv \
  --tickers AAPL MSFT
```

La commande telecharge les donnees depuis la derniere date de chaque ticker, fusionne sans doublons et ecrit le CSV de façon atomique. Si le fichier n'existe pas, il est cree.

Les commandes `train`, `predict` et `backtest` actualisent automatiquement un CSV avant leur execution par defaut. Utilisez `--no-refresh` pour desactivate cette actualisation, notamment pour des tests hors ligne.

Pour actualiser le fichier chaque jour après la clôture, planifiez cette commande avec `cron` ou GitHub Actions, par exemple :

```cron
0 18 * * 1-5 cd /chemin/du/projet && .venv/bin/bourse-prediction update --data data/market_data.csv --tickers AAPL MSFT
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

Avec `yfinance` :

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

## Backtest du portefeuille virtuel

Portefeuille virtuel de 1 000 €, avec ventes à découvert pour les signaux `baisse` :

```bash
bourse-prediction backtest \
  --tickers AAPL MSFT \
  --start 2015-01-01 \
  --capital 1000 \
  --mode long-short \
  --output-dir artifacts/backtest-long-short
```

Pour tester uniquement les positions longues :

```bash
bourse-prediction backtest \
  --tickers AAPL MSFT \
  --start 2015-01-01 \
  --capital 1000 \
  --mode long \
  --output-dir artifacts/backtest-long
```

Le backtest utilise uniquement des signaux produits en validation chronologique. Chaque jour, la valeur courante du portefeuille est repartie egalement entre les positions actives. Le benchmark est un portefeuille à poids égal rééquilibré chaque jour. Les fichiers produits sont `summary.json`, `daily.csv` et `signals.csv`.

Le backtest est virtuel et ne prend pas en compte les frais, le slippage, le financement des positions courtes, la fiscalité ou la liquidité.

## Validation

Le modele produit des metriques sur des predictions hors echantillon : exactitude globale, exactitude équilibrée, perte logarithmique, score de Brier, couverture des signaux confiants et exactitude parmi ces signaux. Voir [docs/MODEL.md](docs/MODEL.md) pour la methode et les limites.

## Tests

```bash
.venv/bin/python -m pytest -q
```
