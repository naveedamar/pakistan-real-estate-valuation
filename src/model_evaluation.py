from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from src.data_loader import PROJECT_ROOT
from src.evaluation_plots import save_evaluation_figures
from src.feature_engineering import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    select_features_target,
    split_listings,
    validation_groups,
)
from src.preprocessing import DEFAULT_CLEANED_FILENAME, PROCESSED_DATA_DIR, ROOM_COLUMNS
from src.train_models import (
    METRICS_DIR,
    MODELS_DIR,
    REPORT_FILENAME,
    WORKING_MEMORY_MIB,
)

MODEL_LABELS = {"linear_regression": "Linear Regression", "knn_regressor": "KNN"}
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
EVALUATION_FILENAME = "test_evaluation.json"
DEPLOYMENT_FILENAME = "best_model.joblib"
METADATA_FILENAME = "best_model.metadata.json"
MIN_REPORT_GROUP = 10
CONTACT_OR_ADDRESS = re.compile(
    r"https?://|www\.|@[\w.-]+\.[a-z]{2,}|"
    r"(?<!\d)(?:\+?92|0)[- .]?\d{3}[- .]?\d{7}(?!\d)|"
    r"\b(?:house|flat|plot)\s+(?:number|no\.?)(?:\s|$)",
    re.IGNORECASE,
)
LIMITATIONS = (
    "Predicts historical advertised asking prices, which differ from realized transaction prices.",
    (
        "Listings span August 2018 to August 2019 in five cities. "
        "The holdout measures same-snapshot generalization."
    ),
    "Residential plots are absent from the source. Predictions for unsupported segments are unvalidated.",
    "Listing groups are heuristic and cannot identify every repost or related property.",
    "Rare neighborhoods are pooled. Aggregate test results can mask local error differences.",
    "Linear coefficients are affected by collinearity and can extrapolate to implausible prices.",
)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(actual, predicted))
    return {
        "mae_pkr": float(mean_absolute_error(actual, predicted)),
        "mse_pkr_squared": mse,
        "rmse_pkr": float(np.sqrt(mse)),
        "r2": float(r2_score(actual, predicted)),
    }


def validate_prediction_inputs(inputs: pd.DataFrame) -> pd.DataFrame:
    """Check the six model inputs while preserving supported missing values."""
    if (
        not isinstance(inputs, pd.DataFrame)
        or inputs.empty
        or not inputs.columns.is_unique
    ):
        raise ValueError("Provide a nonempty DataFrame with unique feature columns.")
    missing = [column for column in FEATURE_COLUMNS if column not in inputs]
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(missing)}")
    features = inputs[list(FEATURE_COLUMNS)].copy()
    for column in CATEGORICAL_FEATURES:
        values = features[column].dropna()
        if not values.map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"{column} must contain text or missing values.")
    for column in NUMERICAL_FEATURES:
        raw = features[column]
        values = pd.to_numeric(raw, errors="coerce")
        valid = np.isfinite(values)
        if column in ROOM_COLUMNS:
            valid &= values.ge(0) & values.mod(1).eq(0)
        else:
            valid &= values.gt(0)
        if (raw.notna() & ~valid.fillna(False)).any():
            raise ValueError(f"Invalid numerical value in {column}.")
        features[column] = values
    return features


def load_prediction_pipeline(path: Path) -> Pipeline:
    """Load a trusted project artifact and verify its fitted input schema."""
    model = joblib.load(path)
    if not isinstance(model, Pipeline) or list(model.named_steps) != [
        "features",
        "regressor",
    ]:
        raise ValueError(f"{path.name} is not a project prediction pipeline.")
    check_is_fitted(model)
    if tuple(model.named_steps["features"].feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError(f"{path.name} has an incompatible feature schema.")
    return model


def public_release_audit(pipeline: Pipeline) -> dict:
    regressor = pipeline.named_steps["regressor"]
    if isinstance(regressor, KNeighborsRegressor):
        return {
            "eligible": False,
            "retained_training_rows": int(regressor.n_samples_fit_),
            "reason": "KNN retains transformed training vectors and individual asking prices.",
        }
    if type(regressor) is not LinearRegression:
        return {"eligible": False, "reason": "Unexpected regressor type."}

    checked, flagged = audit_category_labels(pipeline.named_steps["features"])
    allowed = regressor.get_params().keys() | {
        "n_features_in_",
        "feature_names_in_",
        "coef_",
        "intercept_",
        "rank_",
        "singular_",
    }
    if set(vars(regressor)) - allowed or flagged:
        return {
            "eligible": False,
            "flagged_category_labels": flagged,
            "reason": "Unexpected fitted state or contact/address pattern in the category vocabulary.",
        }
    return {
        "eligible": True,
        "retained_training_rows": 0,
        "category_labels_checked": checked,
        "flagged_category_labels": 0,
        "reason": "Linear coefficients, preprocessing aggregates, and locality/category labels only.",
    }


def audit_category_labels(features: Pipeline) -> tuple[int, int]:
    transformers = features.named_steps["columns"].named_transformers_
    encoders = (transformers["category"], transformers["neighborhood"])
    labels = [
        str(label)
        for encoder in encoders
        for group in encoder.categories_
        for label in group
    ]
    return len(labels), sum(bool(CONTACT_OR_ADDRESS.search(label)) for label in labels)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_reserved_split(
    data_path: Path, training_dataset: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    with data_path.open("rb") as handle:
        if (
            hashlib.file_digest(handle, "sha256").hexdigest()
            != training_dataset["sha256"]
        ):
            raise ValueError(
                "Cleaned CSV differs from the data recorded during training."
            )
        handle.seek(0)
        train, test = split_listings(pd.read_csv(handle))

    groups_train, groups_test = validation_groups(train), validation_groups(test)
    expected = (
        training_dataset["training_rows"],
        training_dataset["reserved_test_rows"],
        training_dataset["training_groups"],
        training_dataset["reserved_test_groups"],
    )
    actual = (len(train), len(test), groups_train.nunique(), groups_test.nunique())
    if actual != expected or set(groups_train).intersection(groups_test):
        raise ValueError("The recovered split does not match the training report.")
    return train, test


def _predict(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    predictions = np.asarray(model.predict(features), dtype=float)
    if predictions.shape != (len(features),) or not np.isfinite(predictions).all():
        raise ValueError("Model predictions must be one finite number per listing.")
    return predictions


def _segment_errors(frame: pd.DataFrame, group: str) -> list[dict]:
    summary = frame.groupby(group, observed=True, dropna=False).agg(
        listings=("error", "size"),
        mae_pkr=("absolute_error", "mean"),
        mse=("squared_error", "mean"),
        mean_error_pkr=("error", "mean"),
    )
    summary["rmse_pkr"] = np.sqrt(summary.pop("mse"))
    rows = []
    for segment, values in summary.iterrows():
        count = int(values["listings"])
        rows.append(
            {
                "segment": str(segment),
                "listings": count,
                **{
                    name: float(values[name]) if count >= MIN_REPORT_GROUP else None
                    for name in ("mae_pkr", "rmse_pkr", "mean_error_pkr")
                },
            }
        )
    return rows


def error_analysis(
    features: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
    support: pd.Series,
) -> dict:
    frame = (
        features[["city", "property_type", "area_sqft"]].reset_index(drop=True).copy()
    )
    frame["actual"] = actual
    frame["predicted"] = predicted
    frame["error"] = predicted - actual
    frame["absolute_error"] = frame["error"].abs()
    frame["squared_error"] = frame["error"] ** 2
    frame["price_band"] = pd.cut(
        actual,
        [0, 5e6, 1e7, 2.5e7, 5e7, 1e8, np.inf],
        labels=[
            "Under 50 lakh",
            "50 lakh–1 cr",
            "1–2.5 cr",
            "2.5–5 cr",
            "5–10 cr",
            "10 cr+",
        ],
        right=False,
    )
    frame["neighborhood_support"] = pd.cut(
        support.to_numpy(),
        [-1, 0, 19, 99, 499, np.inf],
        labels=["Unseen", "1–19", "20–99", "100–499", "500+"],
    )
    # Release bands and rounded errors in place of exact listing prices.
    largest = frame.nlargest(5, "absolute_error").copy()
    largest["area_band_sqft"] = pd.cut(
        largest["area_sqft"],
        [0, 1000, 2500, 5000, 10000, np.inf],
        labels=["Under 1,000", "1,000–2,499", "2,500–4,999", "5,000–9,999", "10,000+"],
        right=False,
    )
    cases = []
    for row in largest.itertuples():
        cases.append(
            {
                "city": row.city,
                "property_type": row.property_type,
                "area_band_sqft": str(row.area_band_sqft),
                "asking_price_band": str(row.price_band),
                "direction": "underestimate" if row.error < 0 else "overestimate",
                "absolute_error_pkr_rounded": int(
                    round(row.absolute_error / 1e7) * 1e7
                ),
            }
        )
    return {
        "mean_error_pkr": float(frame["error"].mean()),
        "median_error_pkr": float(frame["error"].median()),
        "underestimation_fraction": float(frame["error"].lt(0).mean()),
        "nonpositive_predictions": int(frame["predicted"].le(0).sum()),
        "largest_errors": cases,
        "by_city": _segment_errors(frame, "city"),
        "by_property_type": _segment_errors(frame, "property_type"),
        "by_price_band": _segment_errors(frame, "price_band"),
        "by_neighborhood_support": _segment_errors(frame, "neighborhood_support"),
    }


def export_public_model(source: Path, destination: Path, probe: pd.DataFrame) -> str:
    original = load_prediction_pipeline(source)
    if not public_release_audit(original)["eligible"]:
        raise ValueError("This pipeline is ineligible for public distribution.")
    expected = _predict(original, probe)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        staged = Path(staging_dir) / destination.name
        shutil.copyfile(source, staged)
        np.testing.assert_array_equal(
            _predict(load_prediction_pipeline(staged), probe), expected
        )
        fingerprint = _file_sha256(staged)
        staged.replace(destination)
    return fingerprint


def _cv_scores(training: dict) -> dict[str, float]:
    scores = training["cross_validation"]
    return {
        "linear_regression": scores["linear_regression"]["mean_rmse_pkr"],
        "knn_regressor": scores["best_knn"]["mean_rmse_pkr"],
    }


def evaluate_models(
    data_path: Path, models_dir: Path, metrics_dir: Path, figures_dir: Path
) -> dict:
    training = json.loads((metrics_dir / REPORT_FILENAME).read_text(encoding="utf-8"))
    train, test = load_reserved_split(data_path, training["dataset"])
    X, prices = select_features_target(test)
    X = validate_prediction_inputs(X)
    actual = prices.to_numpy(dtype=float)

    paths, models, audits = {}, {}, {}
    cv_scores = _cv_scores(training)
    for name in MODEL_LABELS:
        trained = training["models"][name]
        path = models_dir / trained["filename"]
        if path.stat().st_size != trained["bytes"]:
            raise ValueError(f"{path.name} differs in size from the training report.")
        model = load_prediction_pipeline(path)
        if model.named_steps["regressor"].get_params() != trained["config"]:
            raise ValueError(f"{path.name} has unexpected model parameters.")
        paths[name] = path
        models[name] = model
        audits[name] = public_release_audit(model)

    eligible = [name for name, audit in audits.items() if audit["eligible"]]
    if not eligible:
        raise ValueError("No public-release-eligible pipelines are available.")
    selected = min(eligible, key=cv_scores.__getitem__)
    cv_winner = min(cv_scores, key=cv_scores.__getitem__)
    normalize = models[selected].named_steps["features"].named_steps["normalize"]
    support = normalize.transform(train)["location"].value_counts()
    support = normalize.transform(X)["location"].map(support).fillna(0).astype(int)
    comparison, predictions = {}, {}

    with threadpool_limits(limits=1), config_context(working_memory=WORKING_MEMORY_MIB):
        for name, model in models.items():
            start = perf_counter()
            predicted = _predict(model, X)
            seconds = perf_counter() - start
            predictions[name] = predicted
            # Single-query timing uses training examples only.
            probe = validate_prediction_inputs(train.head(20))
            timings = []
            for row in range(len(probe)):
                start = perf_counter()
                _predict(model, probe.iloc[[row]])
                timings.append((perf_counter() - start) * 1000)
            metrics = regression_metrics(actual, predicted)
            comparison[name] = {
                "cv_rmse_pkr": cv_scores[name],
                **metrics,
                "test_minus_cv_rmse_pkr": metrics["rmse_pkr"] - cv_scores[name],
                "test_batch_seconds": seconds,
                "median_single_prediction_ms": float(np.median(timings)),
                "artifact_bytes": paths[name].stat().st_size,
                "artifact_sha256": _file_sha256(paths[name]),
                "error_analysis": error_analysis(X, actual, predicted, support),
                "public_release_audit": audits[name],
            }

        destination = models_dir / DEPLOYMENT_FILENAME
        digest = export_public_model(paths[selected], destination, probe)

    report = {
        "test_rows": len(test),
        "prediction_error": "predicted minus actual",
        "minimum_reported_segment_rows": MIN_REPORT_GROUP,
        "protocol": "Single reserved Phase 5 group holdout, identical rows for both fitted pipelines.",
        "timing_protocol": "One native thread. Batch includes preprocessing. Single-query median uses 20 training rows.",
        "training_dataset": training["dataset"],
        "cross_validation_winner": cv_winner,
        "selected_public_model": selected,
        "selection_rule": "Lowest training CV RMSE among public-release-eligible pipelines.",
        "models": comparison,
        "limitations": LIMITATIONS,
    }
    selected_results = {
        key: value
        for key, value in comparison[selected].items()
        if key != "error_analysis"
    }
    metadata = {
        "selected_algorithm": MODEL_LABELS[selected],
        "artifact": destination.name,
        "artifact_sha256": digest,
        "artifact_bytes": destination.stat().st_size,
        "required_input_features": list(FEATURE_COLUMNS),
        "prediction_target": "Historical residential sale listing asking price",
        "prediction_units": "PKR",
        "hyperparameters": training["models"][selected]["config"],
        "evaluation_metrics": selected_results,
        "training_dataset": training["dataset"],
        "versions": training["versions"],
        "selection_rule": report["selection_rule"],
        "limitations": LIMITATIONS,
    }
    for path, content in (
        (metrics_dir / EVALUATION_FILENAME, report),
        (models_dir / METADATA_FILENAME, metadata),
    ):
        path.write_text(
            json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    save_evaluation_figures(
        actual,
        predictions,
        comparison,
        training["cross_validation"]["knn_candidates"],
        figures_dir,
        MODEL_LABELS,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the fitted pipelines on the reserved test data."
    )
    parser.add_argument(
        "--data", type=Path, default=PROCESSED_DATA_DIR / DEFAULT_CLEANED_FILENAME
    )
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    report = evaluate_models(
        args.data, args.models_dir, args.metrics_dir, args.figures_dir
    )
    for name, result in report["models"].items():
        print(
            f"{MODEL_LABELS[name]}: test RMSE PKR {result['rmse_pkr']:,.0f}, "
            f"MAE PKR {result['mae_pkr']:,.0f}, R² {result['r2']:.4f}"
        )
    print(
        f"Public deployment pipeline: {MODEL_LABELS[report['selected_public_model']]}"
    )


if __name__ == "__main__":
    main()
