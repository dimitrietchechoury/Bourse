# Bourse Prediction

Outil Python de prediction de la hausse des valeurs boursieres au lendemain avec scikit-learn et Streamlit.

> Cet outil est destine a l'aide a l'analyse et a la recherche. Le seuil de 70 % correspond a une probabilite estimee par le modele, pas a une garantie de 70 % de predictions correctes. Aucune performance financière n'est promise.

## Fonctionnalités

- Recuperation de plusieurs tickers avec `yfinance`, ou import d'un fichier CSV.
- Mise a jour quotidienne des donnees, sans doublons, et actualisation automatique des CSV avant chaque utilisation.
- Calcul de 24 features a partir des donnees OHLCV : rendements, volatilites, moyennes mobiles, MACD, RSI, Bandes de Bollinger, volumes, calendrier et probabilite historique de hausse sur 21 seances.
- Comparaison de `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `ExtraTreesClassifier` et `GradientBoostingClassifier`, avec un régresseur associé pour estimer le rendement, puis selection du meilleur modele sur la validation.
- Signaux `hausse` ou `neutre` uniquement : le rendement estimé doit être supérieur à 1,75 % et la probabilité de dépasser 1,75 % doit être strictement supérieure à 0,70 par defaut.
- Interface Streamlit avec un bouton qui affiche les valeurs a surveiller pour le lendemain.
- Backtest d'un portefeuille virtuel de 1 000 € en mode long-only ou long-short, avec selection du modele dans chaque fold externe.
- Sauvegarde du modele, des metriques de validation et de la comparaison des modeles dans un fichier `joblib`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Interface graphique

Lancez l'application Streamlit :

```bash
streamlit run app.py
```

Ouvrez l'adresse locale indiquée par Streamlit, généralement `http://localhost:8501`. L’application utilise par défaut l’univers `global_liquid`, qui regroupe 437 actions et ETF liquides validés sur plusieurs places mondiales. L’univers `all` conserve les 14 tickers initiaux du projet. Vous pouvez choisir un autre univers prédéfini, sans saisir de tickers manuellement. Le bouton **« Afficher les valeurs à surveiller pour le lendemain »** affiche uniquement les signaux `hausse` qui remplissent les deux conditions : `expected_return > 0,0175` et `probability_hausse > 0,70`. La colonne `prediction_date` indique le prochain jour de bourse. Si aucune valeur ne remplit ces conditions, un message l'indique. Les ventes automatiques sont simulées dans le portefeuille virtuel ; aucun ordre réel n'est placé.

Pour utiliser un univers prédéfini, entraînez d'abord le modèle avec le même univers, par exemple :

```bash
bourse-prediction train --universe all --output artifacts/model.joblib
```

Par défaut, l'entraînement utilise les **cinq dernières années**, un horizon d'**une séance** et une cible de **rendement supérieur à 1,75 %** (`--target-return 0.0175`). Le signal `hausse` exige à la fois un rendement estimé supérieur à **1,75 %** et une probabilité **strictement supérieure à 70 %** de dépasser cette cible (`--threshold 0.70`). Vous pouvez modifier ces valeurs dans le formulaire ou avec les options `--start`, `--horizon-sessions`, `--target-return` et `--threshold`.

Les ETF répliquent des indices ; ils ne sont pas les indices eux-mêmes.

Le bouton **« Mettre à jour les données et réentraîner le modèle »** télécharge les dernières données financières, actualise les actualités si la case correspondante est cochée, puis réentraîne et sauvegarde le modèle. Aucun planificateur n'est nécessaire pour déclencher cette mise à jour.

![Aperçu de l'interface Streamlit](docs/interface-preview.png)

## Interface backend

Le tableau de bord backend utilise des onglets et des formulaires modifiables pour couvrir les fonctions principales :

- **Entraîner** : source de données, période, modèles, folds, seuil et actualités ;
- **Prédiction** : modèle, source, période et sortie CSV ;
- **Backtest IA** : capital, mode, seuil, folds, horizon en séances, prise de profit à +1,5 %, stop loss à -2 %, stop suiveur ATR, modèles et actualités ;
- **Backtest tendance** : capital, risque, limites de position, ATR, frais, slippage et liquidité ;
- **Données** : actualisation du CSV financier ;
- **Actualités** : collecte quotidienne des articles.

Chaque formulaire appelle la commande CLI correspondante et affiche le résultat JSON ou le tableau de prédiction.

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

## Univers d'ETF prédéfinis

Plusieurs univers sont disponibles avec `--universe` :

- `core` : SPY, QQQ, DIA, IWM, VTI ;
- `global` : SPY, QQQ, VTI, VEA, VWO ;
- `sectors` : XLK, XLF, XLE, XLV, XLI ;
- `extended` : les 12 ETF combinant indices, marché total, international et secteurs ;
- `all` : les 14 tickers initiaux du projet ;
- `global_liquid` : 437 actions et ETF liquides validés sur plusieurs places mondiales, utilisé par défaut dans l’application.

L’univers `global_liquid` est un ensemble figé construit à partir d'une [base publique de références mondiales](https://github.com/adanos-software/free-ticker-database) et de filtres de prix, de volume et de valeur échangée. Il ne prétend pas couvrir exhaustivement tous les titres cotés dans le monde. Les tickers sans données disponibles sont ignorés lors du téléchargement et signalés dans les attributs du DataFrame.

Exemple de backtest avec l'univers élargi :

```bash
bourse-prediction backtest \
  --universe extended \
  --start 2025-01-01 \
  --capital 1000 \
  --output-dir artifacts/backtest-extended
```

L'option est disponible avec `train`, `predict`, `backtest`, `news-update` et dans l'interface Streamlit. Les ETF répliquent des indices ; ils ne sont pas les indices eux-mêmes. Ajouter des positions peut diversifier le portefeuille, mais ne garantit pas un meilleur rendement et peut augmenter les frais, la corrélation et le drawdown.

## Actualités quotidiennes

Collectez et stockez les actualités des tickers et les flux RSS généraux finance, économie et politique :

```bash
bourse-prediction news-update \
  --data data/news.csv \
  --universe all
```

La commande fusionne les articles sans doublons. Les articles généraux utilisent le ticker `ALL` et sont répliqués sur chaque ticker lors de la création des features. Six features de base sont calculées à partir des titres : nombre d'articles à 1, 5 et 21 jours et sentiment à 1, 5 et 21 jours. Six features supplémentaires suivent le nombre et le sentiment des articles à 5 jours pour chaque catégorie `finance`, `economie` et `politique`. Le sentiment est un score lexical simple entre -1 et 1. Pour éviter toute fuite temporelle, les features à la date `t` utilisent uniquement l'actualité jusqu'à `t-1`.

Utilisez `--news-data data/news.csv` avec `train`, `predict` ou le backtest IA. L'actualisation du fichier et la collecte RSS générale sont automatiques par défaut ; `--no-news-refresh` et `--no-general-news` les désactivent pour les tests hors ligne ou une collecte limitée aux tickers. L'onglet **Actualités** de l'interface et le bouton de réentraînement utilisent ces mêmes sources. Planifiez `news-update` chaque jour avec `cron` ou GitHub Actions pour constituer progressivement un historique.

**Limite importante :** `yfinance` et les flux RSS ne fournissent que peu d'articles récents, pas une archive historique complète. Un backtest sur plusieurs années avec des actualités n'est donc pas encore représentatif. Pour une évaluation fiable, il faut accumuler les articles chaque jour ou utiliser une source historique.

## Entrainement et comparaison des modèles

Avec `yfinance` :

```bash
bourse-prediction train \
  --tickers AAPL MSFT SAN.PA \
  --start 2015-01-01 \
  --output artifacts/model.joblib
```

Par defaut, les cinq classificateurs sont comparés avec une validation chronologique, chacun avec son régresseur associé (`Ridge`, forêts aléatoires, gradient boosting, Extra Trees ou HistGradientBoosting). Le meilleur est selectionné selon le `selective_score`, qui combine l'exactitude des signaux confiants et leur couverture ; l'erreur de régression sert de critère de départage. Pour limiter la comparaison :

```bash
bourse-prediction train \
  --data prices.csv \
  --models logistic_regression random_forest \
  --output artifacts/model.joblib
```

La sortie JSON et l'artefact `joblib` contiennent `selected_model`, `model_comparison` et les metriques du modele sélectionné.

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

La sortie contient la date de reference, le ticker, le signal, la confiance, les probabilites de hausse et de baisse et le rendement estimé `expected_return`. Le signal concerne le prochain jour de bourse et une hausse de plus de 1,75 % :

- `hausse` si `expected_return > 0,0175` **et** `probability_hausse > 0,70` ;
- `neutre` sinon, y compris si une seule de ces conditions est remplie ; aucune position courte n'est générée.

## Backtest du portefeuille virtuel

Portefeuille virtuel de 1 000 €, avec uniquement des positions longues pour les signaux `hausse` :

```bash
bourse-prediction backtest \
  --tickers AAPL MSFT \
  --start 2015-01-01 \
  --capital 1000 \
  --mode long \
  --output-dir artifacts/backtest-long
```

Le backtest IA utilise une validation imbriquée : le modele est sélectionné uniquement sur les données d'entraînement de chaque fold externe, puis évalué sur le fold suivant. La cible est un **rendement supérieur à 1,75 % au prochain jour de bourse**, avec un signal `hausse` uniquement si `expected_return > 0,0175` et `probability_hausse > 0,70`. Chaque signal est exécuté au close de sa date. Une position est vendue dès que le gain atteint **+1,5 %** (`take_profit`) ou que la perte atteint **-2 %** (`stop_loss`), au plus tard au prochain jour de bourse ou plus tôt si le **stop suiveur ATR** est touché ; par défaut, le stop est relevé à `plus haut close - 2 × ATR`. Les frais et le slippage sont de 0,1 % par exécution par défaut, avec un maximum de 20 % par position et 60 % investi. Le benchmark est un portefeuille à poids égal rééquilibré chaque jour. Les fichiers produits sont `summary.json`, `daily.csv`, `signals.csv` et `trades.csv`. Les paramètres `--take-profit` et `--stop-loss` règlent les sorties (+1,5 % et -2 % par défaut) ; leur valeur à 0 les désactive.

Le backtest reste virtuel : aucune position courte n'est générée ; la fiscalité, la liquidité et l'exécution réelle ne sont pas simulées. La vente automatique concerne uniquement ce portefeuille virtuel.

## Stratégie tendance/ATR (long-only)

La stratégie règles est disponible avec `--strategy trend` :

```bash
bourse-prediction backtest \
  --tickers AAPL MSFT \
  --start 2015-01-01 \
  --capital 1000 \
  --strategy trend \
  --output-dir artifacts/backtest-trend
```

Au close, un signal d'achat est créé si le cours est au-dessus de la SMA 200, si la SMA 50 est au-dessus de la SMA 200, si le momentum à 20 jours et la force relative à 20 jours sont positifs, et si le prix et le volume moyen satisfont les seuils de liquidité. L'achat est exécuté au prochain open.

La sortie est déclenchée au prochain open si le close passe sous la SMA 50, ou pendant la séance si le plus bas touche le stop suiveur basé sur 2 ATR. La taille de position limite le risque à `--risk` du portefeuille par trade (0,5 % par defaut), avec un maximum de 20 % par valeur et 60 % investi. Les parts fractionnaires sont autorisées dans la simulation.

Les frais et le slippage sont de 0,1 % par exécution par defaut et sont configurables avec `--fees` et `--slippage`. Le benchmark est un buy-and-hold à poids égal, hors frais. Le backtest produit `daily.csv`, `trades.csv` et `summary.json`.

## Validation

Le modele produit des metriques sur des predictions hors echantillon : exactitude globale, exactitude équilibrée, perte logarithmique, score de Brier, couverture des signaux remplissant les deux conditions, exactitude parmi ces signaux et `selective_score`. Les metriques de régression incluent aussi l'erreur absolue moyenne, la racine de l'erreur quadratique moyenne et le biais. Voir [docs/MODEL.md](docs/MODEL.md) pour la methode et les limites.

## Tests

```bash
.venv/bin/python -m pytest -q
```
