# Approche du modele

## Objectif

Le modele prédit la direction du rendement du prochain jour de marche pour chaque ticker :

- cible `1` si `Close(t+1) / Close(t) - 1 > 0` ;
- cible `0` sinon ;
- la derniere ligne de chaque ticker est exclue de l'entrainement car sa cible est inconnue.

## Features

Toutes les features sont calculees par ticker avec des donnees disponibles a la date `t` :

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

1. une standardisation des features numeriques avec `StandardScaler` ;
2. un encodage one-hot du ticker avec `OneHotEncoder` ;
3. une `LogisticRegression` avec `class_weight="balanced"`.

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

## Limites

Un seuil de probabilite de 75 % ne garantit pas une exactitude de 75 %. Les probabilites du modele peuvent etre mal calibrees, notamment en cas de regime de marche changeant. Les metriques hors echantillon doivent etre examinees, ainsi que la couverture des signaux confiants.

Le modele ne prend pas en compte les frais, le slippage, la fiscalite ou la liquidite. Il ne constitue pas un conseil en investissement. Des donnees historiques suffisamment longues et une validation sur des periodes ulterieures sont indispensables avant toute utilisation.
