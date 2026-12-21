# Approche du modele

## Objectif

Le modele prédit si la valeur augmentera de plus de 1,75 % au prochain jour de bourse pour chaque ticker :

- cible de classification `1` si `Close(t+1) / Close(t) - 1 > 0,0175` ;
- cible de régression `next_return = Close(t+1) / Close(t) - 1` ;
- cible `0` pour la classification sinon ;
- la derniere ligne de chaque ticker est exclue de l'entrainement car sa cible est inconnue.

L'horizon est configurable avec `horizon_sessions` ; il est enregistré dans l'artefact du modele et utilisé pour les predictions et le backtest.

## Features

Les features sont calculees par ticker avec des donnees disponibles a la date `t` :

- rendements a 1, 5, 10 et 21 seances ;
- volatilites realisees a 5 et 21 seances ;
- position du close par rapport aux moyennes mobiles a 5, 10, 20 et 50 seances ;
- MACD normalise par le close ;
- RSI a 14 seances, normalise entre 0 et 1 ;
- largeur et position dans les Bandes de Bollinger a 20 seances ;
- amplitude haute/basse, position du close dans l'amplitude et ecart open/close ;
- variation et ratio du volume par rapport a sa moyenne a 20 seances ;
- representations cycliques du jour de la semaine et du mois ;
- probabilite historique de hausse sur 21 seances, calculee uniquement a partir des jours precedents.

La feature `historical_up_probability_21d` est la proportion de jours haussiers parmi les 21 rendements journaliers precedents, decalez d'un jour pour eviter toute fuite. Les features initiales insuffisantes sont exclues de l'entrainement. Les valeurs infinies sont converties en valeurs manquantes.

## Univers d'ETF

Les univers prédéfinis sont :

- `core` : SPY, QQQ, DIA, IWM, VTI ;
- `global` : SPY, QQQ, VTI, VEA, VWO ;
- `sectors` : XLK, XLF, XLE, XLV, XLI ;
- `extended` : SPY, QQQ, DIA, IWM, VTI, VEA, VWO, XLK, XLF, XLE, XLV, XLI ;
- `all` : les 14 tickers initiaux du projet ;
- `global_liquid` : 437 actions et ETF liquides validés sur plusieurs places mondiales, utilisé par défaut.

Ces ETF répliquent des indices boursiers ; ils ne sont pas les indices eux-mêmes. L'univers `extended` augmente le nombre de positions possibles, mais la corrélation entre ETF, les frais et le drawdown doivent être examinés dans le backtest. Un univers plus large ne garantit pas un rendement supérieur.

L'univers `global_liquid` est un ensemble figé de 437 titres construit avec des filtres de liquidité. Il ne couvre pas exhaustivement tous les titres cotés dans le monde et les tickers sans données disponibles sont ignorés lors du téléchargement.

## Actualités et sentiment

La commande `news-update` collecte les articles `yfinance` et, par défaut, les flux RSS généraux de finance, économie et politique. Les articles sont stockés dans un CSV sans doublons avec une colonne `category`. Les articles généraux ont le ticker `ALL` et sont répliqués sur chaque ticker du portefeuille. Douze features sont ajoutées aux features techniques :

- `news_count_1d`, `news_count_5d`, `news_count_21d` ;
- `news_sentiment_1d`, `news_sentiment_5d`, `news_sentiment_21d` ;
- `news_count_finance_5d`, `news_count_economie_5d`, `news_count_politique_5d` ;
- `news_sentiment_finance_5d`, `news_sentiment_economie_5d`, `news_sentiment_politique_5d`.

Le sentiment est calculé avec un lexique simple de mots positifs et négatifs dans les titres, normalisé entre -1 et 1. Les features sont décalées d'un jour calendaire : à la date `t`, elles utilisent uniquement l'actualité jusqu'à `t-1`, ce qui évite d'utiliser l'actualité du jour pour l'horizon de prédiction. Les features d'actualités sont incluses automatiquement dans l'entraînement, la prédiction, le backtest IA et la mise à jour du modèle.

La collecte `yfinance` et les flux RSS ne couvrent que peu d'articles récents. Pour une validation historique robuste, il faut accumuler les actualités chaque jour ou utiliser une source d'archive. Le sentiment lexical est une feature simple et ne remplace pas une analyse d'actualité avancée.

## Pipeline scikit-learn

Chaque candidat combine :

- une standardisation des features numeriques avec `StandardScaler` ;
- un encodage one-hot du ticker avec `OneHotEncoder` ;
- un classificateur : `LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `ExtraTreesClassifier` ou `GradientBoostingClassifier` ;
- un régresseur associé pour estimer `next_return` : `Ridge` pour la régression logistique, puis `RandomForestRegressor`, `HistGradientBoostingRegressor`, `ExtraTreesRegressor` ou `GradientBoostingRegressor`.

## Validation chronologique

La validation utilise `TimeSeriesSplit` sur les dates uniques. La colonne `target_date` permet d'exclure de l'entrainement les lignes dont le rendement cible serait réalisé après la fin du fold d'entrainement. Chaque fold de validation est donc strictement postérieur aux donnees utilisées pour l'entrainement. Les folds dont l'entrainement ne contient qu'une seule classe sont ignorés ; si aucun fold exploitable ne reste, l'entrainement ou le backtest s'arrête avec une erreur explicite.

Le fichier du modele contient les metriques suivantes :

- `accuracy` et `balanced_accuracy` pour les predictions a 0,5 ;
- `log_loss` et `brier_score` pour la qualite des probabilites ;
- `coverage` : proportion de lignes remplissant les conditions du signal quand les rendements estimés sont fournis ;
- `confident_accuracy` : exactitude parmi uniquement ces lignes confiantes ;
- `selective_score` : `confident_accuracy × coverage`, qui récompense à la fois la précision et la couverture des signaux confiants ;
- `mean_confidence` : probabilite maximale moyenne ;
- `expected_return_mean` et `expected_return_above_target` : statistiques des rendements estimés.

Les metriques de régression `mean_absolute_error`, `root_mean_squared_error` et `bias` mesurent l'erreur des rendements estimés sur la validation hors échantillon.

## Comparaison et sélection des modèles

La commande `train` évalue chaque candidat sur les memes folds chronologiques, avec son classificateur et son régresseur. Le modele est sélectionné selon :

1. le `selective_score` le plus élevé, calculé avec les deux conditions du signal ;
2. en cas d'égalité, le `balanced_accuracy` le plus élevé ;
3. puis la couverture, la perte logarithmique et l'erreur quadratique de régression.

L'artefact contient le classificateur et le régresseur sélectionnés, les metriques de tous les candidats, l'horizon et le rendement cible. Le seuil de decision est fixé a 0,70 par defaut et la cible de rendement a 0,0175. La probabilite doit etre strictement superieure au seuil.

## Regle de decision a 70 %

Avec le seuil par defaut `0,70` et la cible `0,0175` :

- `expected_return > 0,0175` **et** `probability_up > 0,70` produit `hausse` ;
- si une seule condition est remplie, ou si aucune ne l'est, le signal est `neutre` ;
- aucun signal `baisse` n'est genere et aucune position courte n'est prise.

`probability_up` est la probabilité estimée que le rendement futur dépasse la cible de 1,75 % ; `expected_return` est la prédiction du régresseur du rendement futur lui-même. Les deux conditions sont donc vérifiées séparément.

## Mise à jour des données

La commande `update` actualise un CSV depuis la derniere date de chaque ticker et supprime les doublons. Les commandes `train`, `predict` et `backtest` actualisent automatiquement un CSV avant utilisation par defaut ; `--no-refresh` desactive ce comportement pour les tests hors ligne. Pour une actualisation stockee chaque jour, planifiez `bourse-prediction update` après la clôture avec `cron` ou GitHub Actions.

## Backtest du portefeuille virtuel

Le backtest part d'un capital virtuel de 1 000 € et utilise une validation imbriquée :

- pour chaque fold externe, les candidats sont comparés uniquement sur les donnees d'entrainement du fold avec une validation interne ;
- le meilleur classificateur et son régresseur associé sont entraînés sur ce fold d'entrainement puis évalués sur le fold externe suivant ;
- le modele sélectionné est enregistré dans la colonne `model_name` des signals, le régresseur dans `regression_model_name` et le rendement estimé dans `expected_return`.

Le backtest ne sélectionne donc pas le modele en utilisant les résultats du fold externe.

- Mode `long` : seul un signal `hausse` cree une position longue ; les autres signaux ne creent pas de position.
- Aucun signal `baisse` n'est genere ; meme en mode `long-short`, seules les positions longues sont prises.
- Les positions sont entrees au close de la date du signal et conservees pendant une seance par defaut.
- Une sortie automatique a lieu des que le gain atteint **+1,5 %** (`take_profit`) ou que la perte atteint **-2 %** (`stop_loss`), au prochain jour de bourse ou plus tot si le stop suiveur ATR est touche. Pour une position longue, le stop initial est `entree - 2 × ATR`, puis relevée avec les plus hauts closes ; le stop loss fixe de -2 % est combiné à cette barriere.
- Les frais et le slippage sont inclus, avec une taille maximale de 20 % par position et 60 % investi par defaut.
- Le benchmark est un portefeuille a poids egal reequilibre chaque jour.

Le resultat comprend la valeur finale, le rendement total, le drawdown maximal, le nombre de jours avec position, les trades et leurs raisons de sortie. Le fichier `trades.csv` est produit pour le backtest IA. Aucune position courte n'est generee ; la fiscalite, la liquidite et l'execution reelle ne sont pas simulees.

## Stratégie tendance/ATR

La stratégie `trend` est une stratégie long-only basée sur des règles fixes, sans entrainement de modele :

- features : SMA 50, SMA 200, momentum à 20 jours, force relative à 20 jours par rapport au benchmark, volume moyen à 20 jours et ATR à 14 jours ;
- signal d'achat au close : close > SMA 200, SMA 50 > SMA 200, momentum 20 > 0, force relative 20 > 0, prix et volume moyen au-dessus des seuils configurés ;
- exécution de l'achat au prochain open ;
- sortie au prochain open si le close est sous la SMA 50, ou pendant la séance si le plus bas touche le stop suiveur ;
- stop initial à `entrée - 2 × ATR`, relevée avec les plus hauts closes ;
- taille de position limitée par le risque par trade, la allocation maximale par valeur, l'exposition maximale et la liquidité disponible ;
- frais et slippage appliqués à chaque achat et vente.

Les parts fractionnaires sont autorisées. Le benchmark est un buy-and-hold à poids égal, hors frais. Les paramètres par defaut sont : risque de 0,5 % par trade, maximum 20 % par position, maximum 60 % investi, 0,1 % de frais et 0,1 % de slippage par exécution, prix minimal de 5 et volume moyen minimal de 20 millions dans la devise des données.

## Limites

Un seuil de probabilite de 70 % ne garantit pas une exactitude de 70 %, et un rendement estimé supérieur à 1,75 % ne garantit pas un gain réel de 1,75 %. Même après comparaison des candidats, les metriques hors echantillon peuvent rester proches du hasard. Les probabilites et les rendements estimés peuvent etre mal calibrees, notamment en cas de regime de marche changeant. Les metriques hors echantillon doivent etre examinees, ainsi que la couverture des signaux confiants.

Le modele ne constitue pas un conseil en investissement. Des donnees historiques suffisamment longues et une validation sur des periodes ulterieures sont indispensables avant toute utilisation.
