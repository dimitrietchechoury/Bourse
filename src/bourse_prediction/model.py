from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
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

from bourse_prediction.features import (
    DEFAULT_HORIZON_SESSIONS,
    DEFAULT_TARGET_RETURN,
    FEATURE_COLUMNS,
    NEWS_FEATURE_COLUMNS,
    add_technical_features,
)

DEFAULT_CONFIDENCE_THRESHOLD = 0.75


def _build_logistic_regression() -> LogisticRegression:
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)


def _build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def _build_hist_gradient_boosting() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42,
    )


def _build_extra_trees() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=100,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def _build_gradient_boosting() -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )


MODEL_BUILDERS = {
    "logistic_regression": _build_logistic_regression,
    "random_forest": _build_random_forest,
    "hist_gradient_boosting": _build_hist_gradient_boosting,
    "extra_trees": _build_extra_trees,
    "gradient_boosting": _build_gradient_boosting,
}
MODEL_NAMES = tuple(MODEL_BUILDERS)


def _validate_threshold(threshold: float) -> None:
    if not 0.5 <= threshold < 1.0:
        raise ValueError("Le seuil de confiance doit etre dans l'intervalle [0.5, 1.0[")


def build_pipeline(
    feature_columns: list[str],
    model_name: str = "logistic_regression",
) -> Pipeline:
    if model_name not in MODEL_BUILDERS:
        raise ValueError(f"Modele inconnu : {model_name}. Choix : {', '.join(MODEL_NAMES)}")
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
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", MODEL_BUILDERS[model_name]()),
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
    signals[probability_up >= threshold] = "hausse"
    return signals, confidence


def create_dataset(
    data: pd.DataFrame,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> tuple[pd.DataFrame, list[str]]:
    featured = add_technical_features(
        data, horizon_sessions=horizon_sessions, target_return=target_return
    )
    feature_columns = [
        column
        for column in FEATURE_COLUMNS + NEWS_FEATURE_COLUMNS
        if column in featured.columns
    ]
    dataset = featured.dropna(
        subset=feature_columns + ["target", "target_date", "Date", "ticker"]
    ).copy()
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
    metrics["selective_score"] = (
        metrics["confident_accuracy"] * metrics["coverage"]
        if metrics["confident_accuracy"] is not None
        else 0.0
    )
    return metrics


def _walk_forward_dataset(
    dataset: pd.DataFrame,
    feature_columns: list[str],
    threshold: float,
    n_splits: int,
    model_name: str,
) -> pd.DataFrame:
    _validate_threshold(threshold)
    if n_splits < 2:
        raise ValueError("Le nombre de folds de validation doit etre superieur ou egal a 2")
    unique_dates = np.sort(dataset["Date"].unique())
    if unique_dates.size <= n_splits:
        raise ValueError("Pas assez de dates uniques pour la validation chronologique")

    features = dataset[feature_columns + ["ticker"]]
    target = dataset["target"].astype(int)
    dates = dataset["Date"]
    target_dates = dataset["target_date"]
    validation_parts = []

    for train_index, test_index in TimeSeriesSplit(n_splits=n_splits).split(unique_dates):
        train_dates = unique_dates[train_index]
        test_dates = unique_dates[test_index]
        train_end = train_dates.max()
        train_mask = (
            dates.isin(train_dates).to_numpy() & (target_dates <= train_end).to_numpy()
        )
        test_mask = dates.isin(test_dates).to_numpy()
        if target.loc[train_mask].nunique() < 2:
            raise ValueError("Un fold d'entrainement ne contient qu'une seule classe")

        pipeline = build_pipeline(feature_columns, model_name=model_name)
        pipeline.fit(features.loc[train_mask], target.loc[train_mask])
        probability_up = _probability_up(pipeline, features.loc[test_mask])
        signals, confidence = signals_from_probabilities(probability_up, threshold)
        part = dataset.loc[test_mask, ["Date", "ticker", "target", "next_return"]].copy()
        part["model_name"] = model_name
        part["probability_up"] = probability_up
        part["probability_down"] = 1 - probability_up
        part["confidence"] = confidence
        part["signal"] = signals
        validation_parts.append(part)

    return pd.concat(validation_parts).sort_values(["Date", "ticker"])


def _walk_forward(
    data: pd.DataFrame,
    threshold: float,
    n_splits: int,
    model_name: str,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    dataset, feature_columns = create_dataset(
        data, horizon_sessions=horizon_sessions, target_return=target_return
    )
    validation = _walk_forward_dataset(
        dataset,
        feature_columns,
        threshold=threshold,
        n_splits=n_splits,
        model_name=model_name,
    )
    return validation, dataset, feature_columns


def walk_forward_predictions(
    data: pd.DataFrame,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
    model_name: str = "logistic_regression",
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> pd.DataFrame:
    validation, _, _ = _walk_forward(
        data,
        threshold=threshold,
        n_splits=n_splits,
        model_name=model_name,
        horizon_sessions=horizon_sessions,
        target_return=target_return,
    )
    return validation


def _build_artifact(
    pipeline: Pipeline,
    dataset: pd.DataFrame,
    feature_columns: list[str],
    threshold: float,
    n_splits: int,
    model_name: str,
    metrics: dict,
    model_comparison: list[dict] | None = None,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> dict:
    artifact = {
        "pipeline": pipeline,
        "feature_columns": feature_columns,
        "categorical_columns": ["ticker"],
        "threshold": threshold,
        "n_splits": n_splits,
        "horizon_sessions": horizon_sessions,
        "target_return": target_return,
        "model_type": model_name,
        "model_name": model_name,
        "metrics": metrics,
        "tickers": sorted(dataset["ticker"].unique().tolist()),
        "training_rows": int(len(dataset)),
        "training_start": dataset["Date"].min().isoformat(),
        "training_end": dataset["Date"].max().isoformat(),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    if model_comparison is not None:
        artifact["model_comparison"] = model_comparison
    return artifact


def train_model(
    data: pd.DataFrame,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
    model_name: str = "logistic_regression",
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> dict:
    validation, dataset, feature_columns = _walk_forward(
        data,
        threshold=threshold,
        n_splits=n_splits,
        model_name=model_name,
        horizon_sessions=horizon_sessions,
        target_return=target_return,
    )
    metrics = evaluate_predictions(
        validation["target"].to_numpy(),
        validation["probability_up"].to_numpy(),
        threshold=threshold,
    )
    features = dataset[feature_columns + ["ticker"]]
    target = dataset["target"].astype(int)
    final_pipeline = build_pipeline(feature_columns, model_name=model_name)
    final_pipeline.fit(features, target)
    return _build_artifact(
        final_pipeline,
        dataset,
        feature_columns,
        threshold,
        n_splits,
        model_name,
        metrics,
        horizon_sessions=horizon_sessions,
        target_return=target_return,
    )


def _compare_on_dataset(
    dataset: pd.DataFrame,
    feature_columns: list[str],
    threshold: float,
    n_splits: int,
    model_names: list[str],
) -> list[dict]:
    results = []
    for model_name in model_names:
        validation = _walk_forward_dataset(
            dataset,
            feature_columns,
            threshold=threshold,
            n_splits=n_splits,
            model_name=model_name,
        )
        metrics = evaluate_predictions(
            validation["target"].to_numpy(),
            validation["probability_up"].to_numpy(),
            threshold=threshold,
        )
        results.append(
            {
                "model_name": model_name,
                "metrics": metrics,
                "validation": validation,
            }
        )
    return results


def _select_best_result(results: list[dict]) -> dict:
    def selection_key(result: dict) -> tuple:
        metrics = result["metrics"]
        balanced_accuracy = metrics["balanced_accuracy"]
        return (
            metrics["selective_score"],
            balanced_accuracy if balanced_accuracy is not None else -1.0,
            metrics["coverage"],
            -metrics["log_loss"],
        )

    return max(results, key=selection_key)


def compare_models(
    data: pd.DataFrame,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
    model_names: list[str] | None = None,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> list[dict]:
    dataset, feature_columns = create_dataset(
        data, horizon_sessions=horizon_sessions, target_return=target_return
    )
    names = list(model_names or MODEL_NAMES)
    results = _compare_on_dataset(
        dataset,
        feature_columns,
        threshold=threshold,
        n_splits=n_splits,
        model_names=names,
    )
    return [
        {"model_name": result["model_name"], "metrics": result["metrics"]}
        for result in results
    ]


def train_best_model(
    data: pd.DataFrame,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
    model_names: list[str] | None = None,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> dict:
    dataset, feature_columns = create_dataset(
        data, horizon_sessions=horizon_sessions, target_return=target_return
    )
    names = list(model_names or MODEL_NAMES)
    results = _compare_on_dataset(
        dataset,
        feature_columns,
        threshold=threshold,
        n_splits=n_splits,
        model_names=names,
    )
    best = _select_best_result(results)
    model_name = best["model_name"]
    features = dataset[feature_columns + ["ticker"]]
    target = dataset["target"].astype(int)
    final_pipeline = build_pipeline(feature_columns, model_name=model_name)
    final_pipeline.fit(features, target)
    comparison = [
        {"model_name": result["model_name"], "metrics": result["metrics"]}
        for result in results
    ]
    return _build_artifact(
        final_pipeline,
        dataset,
        feature_columns,
        threshold,
        n_splits,
        model_name,
        best["metrics"],
        model_comparison=comparison,
        horizon_sessions=horizon_sessions,
        target_return=target_return,
    )


def nested_walk_forward_predictions(
    data: pd.DataFrame,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    n_splits: int = 5,
    model_names: list[str] | None = None,
    inner_splits: int = 3,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    target_return: float = DEFAULT_TARGET_RETURN,
) -> pd.DataFrame:
    if inner_splits < 2:
        raise ValueError("Le nombre de folds internes doit etre superieur ou egal a 2")
    dataset, feature_columns = create_dataset(
        data, horizon_sessions=horizon_sessions, target_return=target_return
    )
    names = list(model_names or MODEL_NAMES)
    unique_dates = np.sort(dataset["Date"].unique())
    if unique_dates.size <= n_splits:
        raise ValueError("Pas assez de dates uniques pour la validation chronologique")

    features = dataset[feature_columns + ["ticker"]]
    target = dataset["target"].astype(int)
    dates = dataset["Date"]
    target_dates = dataset["target_date"]
    validation_parts = []

    for train_index, test_index in TimeSeriesSplit(n_splits=n_splits).split(unique_dates):
        train_dates = unique_dates[train_index]
        test_dates = unique_dates[test_index]
        train_end = train_dates.max()
        train_mask = (
            dates.isin(train_dates).to_numpy() & (target_dates <= train_end).to_numpy()
        )
        test_mask = dates.isin(test_dates).to_numpy()
        train_dataset = dataset.loc[train_mask].copy()
        inner_folds = min(inner_splits, train_dataset["Date"].nunique() - 1)
        if inner_folds < 2:
            raise ValueError("Pas assez de dates pour la validation interne de selection")

        results = _compare_on_dataset(
            train_dataset,
            feature_columns,
            threshold=threshold,
            n_splits=inner_folds,
            model_names=names,
        )
        best = _select_best_result(results)
        model_name = best["model_name"]
        pipeline = build_pipeline(feature_columns, model_name=model_name)
        pipeline.fit(features.loc[train_mask], target.loc[train_mask])
        probability_up = _probability_up(pipeline, features.loc[test_mask])
        signals, confidence = signals_from_probabilities(probability_up, threshold)
        part = dataset.loc[test_mask, ["Date", "ticker", "target", "next_return"]].copy()
        part["model_name"] = model_name
        part["probability_up"] = probability_up
        part["probability_down"] = 1 - probability_up
        part["confidence"] = confidence
        part["signal"] = signals
        validation_parts.append(part)

    return pd.concat(validation_parts).sort_values(["Date", "ticker"])


def predict_latest(artifact: dict, data: pd.DataFrame) -> pd.DataFrame:
    required = {"pipeline", "feature_columns", "threshold"}
    if not required.issubset(artifact):
        raise ValueError("L'artefact du modele est incomplet")

    if "horizon_sessions" not in artifact or "target_return" not in artifact:
        raise ValueError(
            "Ce modele doit etre reentraîne avec un horizon d'une seance et une cible de +2 %."
        )
    feature_columns = list(artifact["feature_columns"])
    horizon_sessions = int(artifact["horizon_sessions"])
    target_return = float(artifact["target_return"])
    featured = add_technical_features(
        data, horizon_sessions=horizon_sessions, target_return=target_return
    )
    missing = [column for column in feature_columns if column not in featured.columns]
    if missing:
        raise ValueError(
            f"Features manquantes pour la prediction : {', '.join(missing)}. "
            "Fournissez les actualités si le modèle les utilise."
        )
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
                "prediction_date": (
                    row["Date"] + pd.offsets.BDay(horizon_sessions)
                ).date().isoformat(),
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
