"""Machine learning prediction models for Netflix content metadata (NumPy + Pandas)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_EVAL_PATH = PROJECT_ROOT / "outputs" / "model_evaluation.json"

GENRE_THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "theme_drama": ("drama",),
    "theme_comedy": ("comed",),
    "theme_action": ("action", "adventure"),
    "theme_crime": ("crime",),
    "theme_thriller_mystery": ("thriller", "myster"),
    "theme_horror": ("horror",),
    "theme_scifi_fantasy": ("sci-fi", "fantasy"),
    "theme_documentary": ("documentar", "docuseries", "science & nature"),
    "theme_romance": ("romantic",),
    "theme_kids_family": ("children", "family", "teen"),
    "theme_anime": ("anime",),
    "theme_international": ("international", "british", "korean", "spanish"),
}


@dataclass
class LogisticRegressionModel:
    """L2-regularized binary Logistic Regression trained with gradient descent."""

    weights: np.ndarray
    bias: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean) / self.std) @ self.weights + self.bias
        z = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


@dataclass
class NaiveBayesModel:
    """Bernoulli/Gaussian-style smoothed Naive Bayes classifier for mixed tabular features."""

    class_priors: np.ndarray
    feature_means: np.ndarray
    feature_vars: np.ndarray
    feature_names: list[str]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probs = []
        for cls_idx in (0, 1):
            mean = self.feature_means[cls_idx]
            var = self.feature_vars[cls_idx]
            prior = np.log(self.class_priors[cls_idx] + 1e-12)
            likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * var) + ((X - mean) ** 2) / var, axis=1)
            log_probs.append(prior + likelihood)
        stacked = np.vstack(log_probs).T
        stacked -= np.max(stacked, axis=1, keepdims=True)
        exp_scores = np.exp(stacked)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return probs[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


@dataclass
class RidgeRegressionModel:
    """Closed-form L2-regularized linear regression model."""

    weights: np.ndarray
    bias: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std) @ self.weights + self.bias


def build_feature_matrix(
    df: pd.DataFrame,
    top_ratings: list[str] | None = None,
    top_countries: list[str] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, list[str]]]:
    """Engineer leak-free numerical, rating, country, and genre-theme features."""
    if top_ratings is None:
        top_ratings = df["rating"].value_counts().head(5).index.tolist()
    if top_countries is None:
        top_countries = (
            df.loc[df["primary_country"] != "Unknown", "primary_country"]
            .value_counts()
            .head(6)
            .index.tolist()
        )

    features = pd.DataFrame(index=df.index)
    features["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(2020).astype(float)
    features["has_director"] = (df["director"].astype(str) != "Unknown").astype(float)
    features["country_count"] = df["countries_list"].apply(
        lambda items: 0.0 if items == ["Unknown"] else float(len(items))
    )
    features["genre_count"] = df["genres_list"].apply(
        lambda items: 0.0 if items == ["Uncategorized"] else float(len(items))
    )
    features["cast_count"] = df["cast"].apply(
        lambda val: 0.0 if str(val) == "Unknown" else float(len([x for x in str(val).split(",") if x.strip()]))
    )
    features["description_word_count"] = df["description"].fillna("").astype(str).apply(
        lambda text: float(len(text.split()))
    )

    for rating in top_ratings:
        features[f"rating_{rating}"] = (df["rating"] == rating).astype(float)

    for country in top_countries:
        features[f"country_{country}"] = df["countries_list"].apply(lambda items: float(country in items))

    listed_lower = df["listed_in"].fillna("").astype(str).str.lower()
    for theme_name, keywords in GENRE_THEME_KEYWORDS.items():
        features[theme_name] = listed_lower.apply(
            lambda txt: float(any(keyword in txt for keyword in keywords))
        )

    metadata = {"top_ratings": top_ratings, "top_countries": top_countries}
    return features.to_numpy(dtype=float), list(features.columns), metadata


def _stratified_split(y: np.ndarray, test_ratio: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic stratified train and test index arrays."""
    rng = np.random.default_rng(seed)
    train_idx_parts: list[np.ndarray] = []
    test_idx_parts: list[np.ndarray] = []

    for cls in np.unique(y):
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_ratio)))
        test_idx_parts.append(cls_indices[:n_test])
        train_idx_parts.append(cls_indices[n_test:])

    train_idx = np.concatenate(train_idx_parts)
    test_idx = np.concatenate(test_idx_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def _fit_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    lr: float = 0.08,
    epochs: int = 1200,
    l2_reg: float = 0.05,
) -> LogisticRegressionModel:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    X_norm = (X_train - mean) / std

    n_samples, n_features = X_norm.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0

    for _ in range(epochs):
        logits = np.clip(X_norm @ weights + bias, -30.0, 30.0)
        preds = 1.0 / (1.0 + np.exp(-logits))
        error = preds - y_train
        grad_w = (X_norm.T @ error) / n_samples + l2_reg * weights / n_samples
        grad_b = float(np.mean(error))
        weights -= lr * grad_w
        bias -= lr * grad_b

    return LogisticRegressionModel(
        weights=weights,
        bias=bias,
        feature_names=feature_names,
        mean=mean,
        std=std,
    )


def _fit_naive_bayes(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
) -> NaiveBayesModel:
    priors = np.array([np.mean(y_train == 0), np.mean(y_train == 1)], dtype=float)
    means = np.vstack([X_train[y_train == 0].mean(axis=0), X_train[y_train == 1].mean(axis=0)])
    vars_ = np.vstack([X_train[y_train == 0].var(axis=0), X_train[y_train == 1].var(axis=0)]) + 1e-2
    return NaiveBayesModel(
        class_priors=priors,
        feature_means=means,
        feature_vars=vars_,
        feature_names=feature_names,
    )


def _fit_ridge_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    alpha: float = 5.0,
) -> RidgeRegressionModel:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    X_norm = (X_train - mean) / std

    y_mean = float(y_train.mean())
    y_centered = y_train - y_mean
    n_features = X_norm.shape[1]
    weights = np.linalg.solve(X_norm.T @ X_norm + alpha * np.eye(n_features), X_norm.T @ y_centered)

    return RidgeRegressionModel(
        weights=weights,
        bias=y_mean,
        feature_names=feature_names,
        mean=mean,
        std=std,
    )


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = max(1, len(y_true))
    accuracy = round((tp + tn) / total, 4)
    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    f1 = round(2 * precision * recall / max(1e-9, precision + recall), 4) if (precision + recall) else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residuals = y_true - y_pred
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return {
        "mae_minutes": round(mae, 2),
        "rmse_minutes": round(rmse, 2),
        "r2_score": round(r2, 4),
    }


def train_and_evaluate_models(
    df: pd.DataFrame,
    output_path: str | Path | None = MODEL_EVAL_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Train classification and regression models and return fitted artifacts & evaluation metrics."""
    clf_df = df[df["type"].isin(["Movie", "TV Show"])].reset_index(drop=True)
    X_clf, feature_names, feat_meta = build_feature_matrix(clf_df)
    y_clf = (clf_df["type"] == "TV Show").astype(int).to_numpy()

    train_idx, test_idx = _stratified_split(y_clf, test_ratio=0.2, seed=seed)
    X_train, X_test = X_clf[train_idx], X_clf[test_idx]
    y_train, y_test = y_clf[train_idx], y_clf[test_idx]

    logreg = _fit_logistic_regression(X_train, y_train, feature_names)
    nb = _fit_naive_bayes(X_train, y_train, feature_names)

    logreg_metrics = _classification_metrics(y_test, logreg.predict(X_test))
    nb_metrics = _classification_metrics(y_test, nb.predict(X_test))

    feature_importance = sorted(
        [
            {"feature": name, "weight": round(float(weight), 4), "abs_weight": round(abs(float(weight)), 4)}
            for name, weight in zip(feature_names, logreg.weights)
        ],
        key=lambda row: row["abs_weight"],
        reverse=True,
    )

    # Regression task: predict Movie runtime (minutes)
    movies_df = clf_df[(clf_df["type"] == "Movie") & clf_df["duration_value"].notna()].reset_index(drop=True)
    X_reg, reg_features, _ = build_feature_matrix(
        movies_df,
        top_ratings=feat_meta["top_ratings"],
        top_countries=feat_meta["top_countries"],
    )
    y_reg = movies_df["duration_value"].astype(float).to_numpy()

    rng = np.random.default_rng(seed)
    reg_indices = np.arange(len(movies_df))
    rng.shuffle(reg_indices)
    n_reg_test = max(4, int(round(0.2 * len(reg_indices))))
    reg_test_idx, reg_train_idx = reg_indices[:n_reg_test], reg_indices[n_reg_test:]

    ridge = _fit_ridge_regression(X_reg[reg_train_idx], y_reg[reg_train_idx], reg_features, alpha=8.0)
    reg_preds = ridge.predict(X_reg[reg_test_idx])
    reg_metrics = _regression_metrics(y_reg[reg_test_idx], reg_preds)

    baseline_pred = np.full_like(y_reg[reg_test_idx], fill_value=float(np.mean(y_reg[reg_train_idx])))
    baseline_metrics = _regression_metrics(y_reg[reg_test_idx], baseline_pred)

    evaluation_summary: dict[str, Any] = {
        "classification_task": {
            "target": "Content Type (0 = Movie, 1 = TV Show)",
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "features_used": feature_names,
            "logistic_regression": logreg_metrics,
            "naive_bayes": nb_metrics,
            "top_feature_weights": feature_importance[:12],
        },
        "regression_task": {
            "target": "Movie Runtime (minutes)",
            "train_samples": int(len(reg_train_idx)),
            "test_samples": int(len(reg_test_idx)),
            "ridge_regression": reg_metrics,
            "mean_baseline": baseline_metrics,
            "sample_predictions": [
                {
                    "title": str(movies_df.iloc[idx]["title"]),
                    "actual_min": round(float(y_reg[idx]), 1),
                    "predicted_min": round(float(pred), 1),
                }
                for idx, pred in zip(reg_test_idx[:8], reg_preds[:8])
            ],
        },
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evaluation_summary, indent=2), encoding="utf-8")

    return {
        "evaluation": evaluation_summary,
        "logistic_regression": logreg,
        "naive_bayes": nb,
        "ridge_regression": ridge,
        "feature_metadata": feat_meta,
    }


def predict_single_title(
    model_bundle: dict[str, Any],
    release_year: int,
    has_director: bool,
    rating: str,
    country: str,
    themes: list[str],
    cast_count: int = 3,
    description_word_count: int = 24,
) -> dict[str, Any]:
    """Predict Content Type and estimated Movie Runtime for user-specified metadata."""
    logreg: LogisticRegressionModel = model_bundle["logistic_regression"]
    ridge: RidgeRegressionModel = model_bundle["ridge_regression"]
    meta = model_bundle["feature_metadata"]

    row_values: list[float] = [
        float(release_year),
        1.0 if has_director else 0.0,
        1.0,  # country_count
        float(max(1, len(themes))),
        float(cast_count),
        float(description_word_count),
    ]
    for top_rating in meta["top_ratings"]:
        row_values.append(1.0 if rating == top_rating else 0.0)
    for top_country in meta["top_countries"]:
        row_values.append(1.0 if country == top_country else 0.0)
    selected_themes = set(themes)
    for theme_name in GENRE_THEME_KEYWORDS:
        row_values.append(1.0 if theme_name in selected_themes else 0.0)

    X_row = np.array([row_values], dtype=float)
    prob_tv_show = float(logreg.predict_proba(X_row)[0])
    predicted_type = "TV Show" if prob_tv_show >= 0.5 else "Movie"
    predicted_runtime = float(np.clip(ridge.predict(X_row)[0], 45.0, 240.0))

    return {
        "predicted_type": predicted_type,
        "probability_tv_show": round(prob_tv_show, 4),
        "probability_movie": round(1.0 - prob_tv_show, 4),
        "estimated_movie_runtime_min": round(predicted_runtime, 1),
    }
