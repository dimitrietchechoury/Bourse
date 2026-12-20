# Approche du modele

## Objectif

Le modele prédit la direction du rendement du prochain jour de marche pour chaque ticker :

- cible `1` si `Close(t+1) / Close(t) - 1 > 0` ;
- cible `0` sinon ;
- la derniere ligne de chaque ticker est exclue de l'entrainement car sa cible est inconnue.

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
- representations cycliques du jour de la semaine et du mois.

Les features initiales insuffisantes sont exclues de l'entrainement. Les valeurs infinies sont converties en valeurs manquantes.

## Pipeline scikit-learn

Le pipeline combine :

- une standardisation des features numeriques avec `StandardScaler` ;
- un encodage one-hot du ticker avec `OneHotEncoder` ;
- une `LogisticRegression` avec `class_weight="balanced"`.

## Validation chronologique

La validation utilise `TimeSeriesSplit` sur les dates uniques. Chaque fold d'entrainement precede strictement les dates de validation, ce qui evite de melanger le futur et le passe. Le modele final est ensuite reajusté sur toutes les donnees valides apres l'evaluation.

Le fichier du modele contient les metriques suivantes :

- `accuracy` et `balanced_accuracy` pour les predictions a 0,5 ;
- `log_loss` et `brier_score` pour la qualite des probabilites ;
- `coverage` : proportion de lignes dont la probabilite maximale atteint le seuil ;
- `confident_accuracy` : exactitude parmi uniquement ces lignes confiantes ;
- `mean_confidence` : probabilite maximale moyenne.

## Regle de decision a 75 %

Avec le seuil par defaut `0,75` :

- `probability_up >= 0,75` produit `hausse` ;
- `probability_down >= 0,75` produit `baisse` ;
- sinon le signal est `neutre`.

## Mise à jour des données

La commande `update` actualise un CSV depuis la derniere date de chaque ticker et supprime les doublons. Les commandes `train`, `predict` et `backtest` actualisent automatiquement un CSV avant utilisation par defaut ; `--no-refresh` desactive ce comportement pour les tests hors ligne. Pour une actualisation stockee chaque jour, planifiez `bourse-prediction update` après la clôture avec `cron` ou GitHub Actions.

## Backtest du portefeuille virtuel

Le backtest part d'un capital virtuel de 1 000 € et utilise uniquement les signaux de la validation chronologique, sans fuite temporelle.

- Mode `long` : seul un signal `hausse` cree une position longue ; les autres signaux ne creent pas de position.
- Mode `long-short` : `hausse` cree une position longue et `baisse` une position courte.
- Chaque jour, la valeur courante du portefeuille est repartitionnee egalement entre les positions actives.
- Le benchmark est un portefeuille a poids egal reequilibre chaque jour.

Le resultat comprend la valeur finale, le rendement total, le drawdown maximal, le nombre de jours avec position et la valeur du benchmark. Les frais, le slippage, le financement des ventes a decouvert, la fiscalite et la liquidite ne sont pas simules.

## Limites

Un seuil de probabilite de 75 % ne garantit pas une exactitude de 75 %. Les probabilites du modele peuvent etre mal calibrees, notamment en cas de regime de marche changeant. Les metriques hors echantillon doivent etre examinees, ainsi que la couverture des signaux confiants.

Le modele ne constitue pas un conseil en investissement. Des donnees historiques suffisamment longues et une validation sur des periodes ulterieures sont indispensables avant toute utilisation.
