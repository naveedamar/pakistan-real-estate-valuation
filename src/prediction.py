from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from src.model_evaluation import (
    audit_category_labels,
    load_prediction_pipeline,
    public_release_audit,
    validate_prediction_inputs,
)
from src.train_models import MODELS_DIR

PRODUCTION_FILENAME = "production_model.joblib"
METADATA_FILENAME = "production_model.metadata.json"

LINEAR_FITTED = {
    "coef_",
    "intercept_",
    "n_features_in_",
    "feature_names_in_",
    "rank_",
    "singular_",
    "n_iter_",
    "solver_",
}
BOOSTING_FITTED = {
    "_baseline_prediction",
    "_bin_mapper",
    "_feature_subsample_rng",
    "_is_categorical_remapped",
    "_loss",
    "_n_features",
    "_predictors",
    "_preprocessor",
    "_random_seed",
    "_scorer",
    "_use_validation_data",
    "do_early_stopping_",
    "is_categorical_",
    "n_features_in_",
    "n_trees_per_iteration_",
    "train_score_",
    "validation_score_",
    "feature_names_in_",
}


def dense_float32(matrix) -> np.ndarray:
    """Convert the bounded encoded feature matrix for histogram boosting."""
    matrix = matrix.astype(np.float32, copy=False)
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def _known_state(estimator, fitted: set[str]) -> bool:
    return not set(vars(estimator)).difference(estimator.get_params(deep=False), fitted)


def audit_optimized_model(features: Pipeline, estimator) -> dict:
    """Check the fitted regressor state and category vocabulary for public release."""
    model = estimator
    if isinstance(model, Pipeline):
        steps = model.named_steps
        dense = steps.get("dense")
        if (
            tuple(steps) != ("dense", "model")
            or type(dense) is not FunctionTransformer
            or dense.func is not dense_float32
        ):
            return {"eligible": False, "reason": "Unexpected regressor pipeline."}
        model = steps["model"]

    log_target = type(model) is TransformedTargetRegressor
    if log_target:
        if (
            model.func is not np.log
            or model.inverse_func is not np.exp
            or not _known_state(model, {"regressor_", "transformer_", "_training_dim"})
            or type(model.transformer_) is not FunctionTransformer
        ):
            return {"eligible": False, "reason": "Unexpected target transformer state."}
        model = model.regressor_

    tree_summary = {}
    if type(model) in (LinearRegression, Ridge):
        storage = "Linear coefficients and preprocessing aggregates."
        approved_state = _known_state(model, LINEAR_FITTED)
    elif type(model) is HistGradientBoostingRegressor:
        storage = "Histogram thresholds, trees with aggregated leaf values, and preprocessing aggregates."
        trees = [tree for iteration in model._predictors for tree in iteration]
        smallest_leaf = min(
            int(tree.nodes["count"][tree.nodes["is_leaf"].astype(bool)].min())
            for tree in trees
        )
        tree_summary = {
            "trees": len(trees),
            "smallest_leaf_rows": smallest_leaf,
            "max_feature_bin_thresholds": max(
                map(len, model._bin_mapper.bin_thresholds_)
            ),
        }
        approved_state = (
            (log_target or model.loss == "gamma")
            and not model.do_early_stopping_
            and model.min_samples_leaf >= 40
            and smallest_leaf >= 40
            and _known_state(model, BOOSTING_FITTED)
        )
    else:
        return public_release_audit(
            Pipeline([("features", features), ("regressor", model)])
        )

    checked, flagged = audit_category_labels(features)
    return {
        "eligible": bool(approved_state and not flagged),
        "retained_training_rows": 0 if approved_state else None,
        "category_labels_checked": checked,
        "flagged_category_labels": flagged,
        **tree_summary,
        "reason": storage
        if approved_state and not flagged
        else "Unexpected fitted state or flagged category labels.",
    }


def load_production_model(path: Path = MODELS_DIR / PRODUCTION_FILENAME) -> Pipeline:
    return load_prediction_pipeline(path)


def predict_prices(pipeline: Pipeline, inputs: pd.DataFrame) -> np.ndarray:
    """Return positive PKR estimates from a validated production input batch."""
    features = validate_prediction_inputs(inputs)
    raw_numeric = inputs[["area_sqft", "bedrooms", "baths"]]
    if raw_numeric.map(lambda value: isinstance(value, (bool, np.bool_))).any().any():
        raise ValueError("Area and room counts must be numerical values.")
    if features["area_sqft"].isna().any():
        raise ValueError("A measured property area in square feet is required.")
    if features["baths"].gt(20).any():
        raise ValueError(
            "Bathroom counts above 20 are outside the supported input rules."
        )

    fitted = pipeline.named_steps["features"]
    normalized = fitted.named_steps["normalize"].transform(features)
    known_values = (
        fitted.named_steps["columns"].named_transformers_["category"].categories_
    )
    for column, known in zip(("city", "property_type"), known_values):
        if known.size == 0 or not normalized[column].isin(known).all():
            raise ValueError(f"An observed {column.replace('_', ' ')} is required.")

    with threadpool_limits(limits=1), np.errstate(over="ignore", invalid="ignore"):
        prices = np.asarray(pipeline.predict(features), dtype=float)
    if (
        prices.shape != (len(features),)
        or not (np.isfinite(prices) & (prices > 0)).all()
    ):
        raise ValueError(
            "The model could not produce a finite, positive asking-price estimate."
        )
    return prices
