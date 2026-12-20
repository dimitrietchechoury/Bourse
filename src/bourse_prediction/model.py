from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bourse_prediction.features import FEATURE_COLUMNS, add_technical_features

DEFAULT_CONFIDENCE_THRESHOLD = 0.75


def _validate_threshold(threshold: float) -> None:
    if not 0.5 <= threshold < 1.0:
        raise ValueError("Le seuil de confiance doit etre dans l'intervalle [0.5, 1.0[")


def build_pipeline(feature_columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), feature_columns),
            (
                "ticker",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["ticker"],
            ),
        ]
    )
    classifier = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def _probability_up(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    classes = list(pipeline.named_steps["classifier"].classes_)
    if 1 not in classes:
        raise ValueError("Le modele doit contenir les deux classes pour calculer une probabilite")
    return pipeline.predict_proba(features)[:, classes.index(1)]


def signals_from_probabilities(
    probability_up: np.ndarray,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    _validate_threshold(threshold)
    probability_up = np.asarray(probability_up, dtype=float)
    probability_down = 1 - probability_up
    confidence = np.maximum(probability_up, probability_down)
    signals = np.full(probability_up.shape, "neutre", dtype=object)
    signals[probability_down >= threshold] = "baisse"
    signals[probability_up >= threshold] = "hausse"
    return signals, confidence


def create_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    featured = add_technical_features(data)
    feature_columns = list(FEATURE_COLUMNS)
    dataset = featured.dropna(subset=feature_columns + ["target", "Date", "ticker"]).copy()
    if dataset.empty:
        raise ValueError("Pas assez de donnees valides pour entrainer le modele")
    dataset["target"] = dataset["target"].astype(int)
    if dataset["target"].nunique() < 2:
        raise ValueError("Les donnees d'entrainement doivent contenir les deux classes")
    return dataset, feature_columns


def evaluate_predictions(
    y_true: np.ndarray,
    probability_up: np.ndarray,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict:
    _validate_threshold(threshold)
    y_true = np.asarray(y_true, dtype=int)
    probability_up = np.asarray(probability_up, dtype=float)
    if y_true.shape != probability_up.shape or y_true.size == 0:
        raise ValueError("Les targets et probabilites doivent avoir la meme forme non vide")

    predicted = (probability_up >= 0.5).astype(int)
    confidence = np.maximum(probability_up, 1 - probability_up)
    confident = confidence >= threshold
    probabilities = np.column_stack([1 - probability_up, probability_up])
    metrics = {
        "rows": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(y_true, predicted))
            if np.unique(y_true).size == 2
            else None
        ),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probability_up)),
        "confident_rows": int(confident.sum()),
        "coverage": float(confident.mean()),
        "confident_accuracy": (
            float(accuracy_score(y_true[confident], predicted[confident]))
            if confident.any()
            else None
        ),
        "mean_confidence": float(confidence.mean()),
    }
    return metrics


def _walk_forward(
    data: pd.DataFrame,
    threshold: float,
    n_splits: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    _validate_threshold(threshold)
    if n_splits < 2:
        raise ValueError("Le nombre de folds de validation doit etre superieur ou egal a 2")

    dataset, feature_columns = create_dataset(data)
    unique_dates = np.sort(dataset["Date"].unique())
    if unique_dates.size <= n_splits:
        raise ValueError("Pas assez de dates uniques pour la validation chronologique")

    features = dataset[feature_columns + ["ticker"]]
    target = dataset["target"].astype(int)
    dates = dataset["Date"]
    validation_parts = []

    for train_index, test_index in TimeSeriesSplit(n_splits=n_splits).split(unique_dates):
        train_dates = unique_dates[train_index]
        test_dates = unique_dates[test_index]
        train_mask = dates.isin(train_dates).to_numpy()
        test_mask = dates.isin(test_dates).to_numpy()
        if target.loc[train_mask].nunique() < 2:
            raise ValueError("Un fold d'entrainement ne contient qu'une seule classe")

        pipeline = build_pipeline(feature_columns)
        pipeline.fit(features.loc[train_mask], target.loc[train_mask])
        probability_up = _probability_up(pipeline, features.loc[test_mask])
        signals, confidence = signals_from_probabilities(probability_up, threshold)
        part = dataset.loc[test_mask, ["Date", "ticker", "target", "next_return"]].copy()
        part["probability_up"] = probability_up
        part["probability_down"] = 1 - probability_up
        part["confidence"] = confidence
        part["signal"] = signals
        validation_parts.append(part)

    validation = pd.concat(validation_parts).sort_values(["Date", "ticker"])
    return validation, dataset, feature_columns


def walk_forward_predictions(
    data: pd.DataFrame,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
) -> pd.DataFrame:
    validation, _, _ = _walk_forward(data, threshold=threshold, n_splits=n_splits)
    return validation


def train_model(
    data: pd.DataFrame,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
) -> dict:
    validation, dataset, feature_columns = _walk_forward(
        data,
        threshold=threshold,
        n_splits=n_splits,
    )
    metrics = evaluate_predictions(
        validation["target"].to_numpy(),
        validation["probability_up"].to_numpy(),
        threshold=threshold,
    )

    features = dataset[feature_columns + ["ticker"]]
    target = dataset["target"].astype(int)
    final_pipeline = build_pipeline(feature_columns)
    final_pipeline.fit(features, target)
    return {
        "pipeline": final_pipeline,
        "feature_columns": feature_columns,
        "categorical_columns": ["ticker"],
        "threshold": threshold,
        "n_splits": n_splits,
        "model_type": "logistic_regression",
        "metrics": metrics,
        "tickers": sorted(dataset["ticker"].unique().tolist()),
        "training_rows": int(len(dataset)),
        "training_start": dataset["Date"].min().isoformat(),
        "training_end": dataset["Date"].max().isoformat(),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }


def predict_latest(artifact: dict, data: pd.DataFrame) -> pd.DataFrame:
    required = {"pipeline", "feature_columns", "threshold"}
    if not required.issubset(artifact):
        raise ValueError("L'artefact du modele est incomplet")

    feature_columns = list(artifact["feature_columns"])
    featured = add_technical_features(data)
    valid = featured.dropna(subset=feature_columns).copy()
    if valid.empty:
        raise ValueError("Pas assez de features valides pour produire une prediction")
    latest = valid.sort_values("Date").groupby("ticker", sort=False).tail(1).copy()
    features = latest[feature_columns + ["ticker"]]
    probability_up = _probability_up(artifact["pipeline"], features)
    threshold = float(artifact["threshold"])
    signals, confidence = signals_from_probabilities(probability_up, threshold)

    records = []
    for index, (_, row) in enumerate(latest.iterrows()):
        prob_up = float(probability_up[index])
        prob_down = 1 - prob_up
        records.append(
            {
                "Date": row["Date"].date().isoformat(),
                "ticker": row["ticker"],
                "signal": signals[index],
                "confidence": float(confidence[index]),
                "probability_hausse": prob_up,
                "probability_baisse": prob_down,
            }
        )

    return pd.DataFrame(records).sort_values("ticker").reset_index(drop=True)


def save_model(artifact: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output)


def load_model(path: str | Path) -> dict:
    artifact = joblib.load(path)
    required = {"pipeline", "feature_columns", "threshold", "metrics"}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError("L'artefact charge n'est pas un modele Bourse Prediction valide")
    return artifact
