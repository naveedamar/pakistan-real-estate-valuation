from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.base import BaseEstimator, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from src.feature_engineering import (
    FEATURE_COLUMNS,
    build_feature_pipeline,
    select_features_target,
    validation_groups,
)
from src.knn import ReusableSearchKNN
from src.model_evaluation import load_reserved_split, regression_metrics
from src.prediction import (
    METADATA_FILENAME,
    PRODUCTION_FILENAME,
    audit_optimized_model,
    dense_float32,
    load_production_model,
    predict_prices,
)
from src.preprocessing import DEFAULT_CLEANED_FILENAME, PROCESSED_DATA_DIR
from src.train_models import (
    METRICS_DIR,
    MODELS_DIR,
    REPORT_FILENAME,
    WORKING_MEMORY_MIB,
)

OPTIMIZATION_REPORT = "model_optimization.json"
ASSESSMENT_SEED = 42
CV_FOLDS = 5
LIMITATIONS = (
    "Asking prices from five cities in 2018–2019 are historical listings.",
    "Internal assessment uses rows from the original training partition and the same market snapshot.",
    "Grouping limits probable repost overlap but cannot establish unique underlying properties.",
    "Rare neighborhoods share a bucket. Cities and property types absent from training are rejected.",
    "Expensive homes can be underestimated. Independent later-period validation is still required.",
)


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator: BaseEstimator
    positive: bool = False
    dense: bool = False

    def pipeline(self) -> Pipeline:
        estimator = clone(self.estimator)
        if self.dense:
            estimator = Pipeline(
                [("dense", FunctionTransformer(dense_float32)), ("model", estimator)]
            )
        return Pipeline(
            [("features", build_feature_pipeline()), ("regressor", estimator)]
        )

    def configuration(self) -> dict:
        logged = isinstance(self.estimator, TransformedTargetRegressor)
        model = self.estimator.regressor if logged else self.estimator
        return {
            "algorithm": type(model).__name__,
            "target_transform": "log/exp" if logged else "identity",
            "parameters": model.get_params(deep=False),
        }


def _logged(model: BaseEstimator) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)


def build_candidates(training_report: dict) -> list[Candidate]:
    knn = training_report["models"]["knn_regressor"]["config"]
    boosting = {
        "max_iter": 180,
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 40,
        "l2_regularization": 0.1,
        "early_stopping": False,
        "random_state": 42,
    }
    return [
        Candidate("linear_pkr_baseline", LinearRegression()),
        Candidate("knn_historical_configuration", ReusableSearchKNN(**knn)),
        Candidate("linear_log_target", _logged(LinearRegression()), positive=True),
        *[
            Candidate(
                f"ridge_log_alpha_{alpha}",
                _logged(Ridge(alpha=alpha, solver="lsqr")),
                positive=True,
            )
            for alpha in (1, 10, 100)
        ],
        Candidate(
            "histogram_boosting_log_target",
            _logged(HistGradientBoostingRegressor(**boosting)),
            positive=True,
            dense=True,
        ),
        Candidate(
            "histogram_boosting_gamma",
            HistGradientBoostingRegressor(loss="gamma", **boosting),
            positive=True,
            dense=True,
        ),
    ]


def split_development(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = validation_groups(train)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=ASSESSMENT_SEED
    )
    development, assessment = next(splitter.split(train, groups=groups))
    return train.iloc[development], train.iloc[assessment]


def summarize_predictions(
    actual: np.ndarray, predicted: np.ndarray, area_sqft: np.ndarray | None = None
) -> dict:
    if predicted.shape != actual.shape:
        raise ValueError("Expected one price estimate per validation row.")
    valid = np.isfinite(predicted)
    summary = {
        "rows": len(actual),
        "nonfinite_predictions": int((~valid).sum()),
        "nonpositive_predictions": int((valid & (predicted <= 0)).sum()),
    }
    if not valid.all():
        return summary

    summary.update(regression_metrics(actual, predicted))
    errors = predicted - actual
    squared_errors = errors**2
    total_error = float(squared_errors.sum())
    summary["mean_error_pkr"] = float(errors.mean())
    bands = {}
    for label, threshold in (
        ("5_crore_and_above", 50e6),
        ("10_crore_and_above", 100e6),
    ):
        mask = actual >= threshold
        if mask.sum() >= 2:
            estimates, prices = predicted[mask], actual[mask]
            bands[label] = {
                "rows": int(mask.sum()),
                **regression_metrics(prices, estimates),
                "mean_error_pkr": float(errors[mask].mean()),
                "squared_error_share": float(squared_errors[mask].sum() / total_error)
                if total_error
                else 0.0,
                "underestimated_fraction": float((estimates < prices).mean()),
            }
    summary["high_value_bands"] = bands
    if area_sqft is not None:
        large_area = area_sqft >= 100_000
        if large_area.any():
            summary["area_100000_sqft_and_above"] = {
                "rows": int(large_area.sum()),
                "max_prediction_pkr": float(predicted[large_area].max()),
                "squared_error_share": float(
                    squared_errors[large_area].sum() / total_error
                )
                if total_error
                else 0.0,
            }
    return summary


def compare_development(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, candidates: list[Candidate]
) -> tuple[dict, list[dict]]:
    forecasts = {candidate.name: np.full(len(y), np.nan) for candidate in candidates}
    scores = {candidate.name: [] for candidate in candidates}
    audits = {}
    fold_reports = []
    splitter = GroupKFold(n_splits=CV_FOLDS)
    for fold, (fit, valid) in enumerate(splitter.split(X, groups=groups), 1):
        start = perf_counter()
        features = build_feature_pipeline()
        fit_sparse = features.fit_transform(X.iloc[fit])
        valid_sparse = features.transform(X.iloc[valid])
        report = {
            "fold": fold,
            "fit_rows": len(fit),
            "validation_rows": len(valid),
            "feature_seconds": perf_counter() - start,
        }
        matrices = {False: (fit_sparse, valid_sparse)}
        if any(candidate.dense for candidate in candidates):
            matrices[True] = (dense_float32(fit_sparse), dense_float32(valid_sparse))
            report["boosting_dense_bytes"] = sum(
                matrix.nbytes for matrix in matrices[True]
            )
        fold_reports.append(report)

        for candidate in candidates:
            estimator = clone(candidate.estimator)
            fit_matrix, valid_matrix = matrices[candidate.dense]
            start = perf_counter()
            estimator.fit(fit_matrix, y.iloc[fit])
            fit_seconds = perf_counter() - start
            start = perf_counter()
            with np.errstate(over="ignore", invalid="ignore"):
                price = estimator.predict(valid_matrix)
            prediction_seconds = perf_counter() - start
            forecasts[candidate.name][valid] = price
            fold_score = summarize_predictions(y.iloc[valid].to_numpy(), price)
            scores[candidate.name].append(
                {
                    "rmse_pkr": fold_score.get("rmse_pkr"),
                    "fit_seconds": fit_seconds,
                    "prediction_seconds": prediction_seconds,
                }
            )
            if fold == 1:
                fitted = estimator
                if candidate.dense:
                    fitted = Pipeline(
                        [
                            ("dense", FunctionTransformer(dense_float32)),
                            ("model", estimator),
                        ]
                    )
                audits[candidate.name] = audit_optimized_model(features, fitted)
        print(f"Development fold {fold}/{CV_FOLDS} complete", flush=True)

    comparisons = {}
    for candidate in candidates:
        name = candidate.name
        metrics = summarize_predictions(
            y.to_numpy(), forecasts[name], X["area_sqft"].to_numpy()
        )
        fold_errors = [fold["rmse_pkr"] for fold in scores[name]]
        comparisons[name] = {
            "config": candidate.configuration(),
            "positive_price_design": candidate.positive,
            "public_release_audit": audits[name],
            "mean_fold_rmse_pkr": float(np.mean(fold_errors))
            if all(value is not None for value in fold_errors)
            else None,
            "out_of_fold": metrics,
            "folds": scores[name],
        }
    return comparisons, fold_reports


def choose_candidate(comparisons: dict) -> str:
    eligible = {
        name: result["mean_fold_rmse_pkr"]
        for name, result in comparisons.items()
        if result["positive_price_design"]
        and result["public_release_audit"]["eligible"]
        and not result["out_of_fold"]["nonpositive_predictions"]
        and not result["out_of_fold"]["nonfinite_predictions"]
    }
    if not eligible:
        raise ValueError(
            "No candidate met the positivity and public-release requirements."
        )
    return min(eligible, key=eligible.__getitem__)


def _assess(
    candidates: list[Candidate], development: pd.DataFrame, assessment: pd.DataFrame
) -> dict:
    X, y = select_features_target(development)
    X_assess, y_assess = select_features_target(assessment)
    results = {}
    for candidate in candidates:
        pipeline = candidate.pipeline()
        start = perf_counter()
        pipeline.fit(X, y)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predictions = pipeline.predict(X_assess)
        prediction_seconds = perf_counter() - start
        results[candidate.name] = {
            **summarize_predictions(
                y_assess.to_numpy(), predictions, X_assess["area_sqft"].to_numpy()
            ),
            "fit_seconds_including_features": fit_seconds,
            "prediction_seconds_including_features": prediction_seconds,
        }
    return results


def _publish(
    candidate: Candidate, train: pd.DataFrame, models_dir: Path
) -> tuple[dict, dict]:
    X, y = select_features_target(train)
    start = perf_counter()
    fitted = candidate.pipeline().fit(X, y)
    fit_seconds = perf_counter() - start
    audit = audit_optimized_model(
        fitted.named_steps["features"], fitted.named_steps["regressor"]
    )
    if not audit["eligible"]:
        raise ValueError("The final fitted pipeline failed the public-release audit.")

    probe = X.head(32)
    estimates = predict_prices(fitted, probe)
    start = perf_counter()
    for index in range(len(probe)):
        predict_prices(fitted, probe.iloc[[index]])
    prediction_ms = 1000 * (perf_counter() - start) / len(probe)

    models_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=models_dir) as directory:
        staged = Path(directory) / PRODUCTION_FILENAME
        joblib.dump(fitted, staged, compress=3)
        loaded = load_production_model(staged)
        np.testing.assert_array_equal(predict_prices(loaded, probe), estimates)
        with staged.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        artifact_bytes = staged.stat().st_size
        staged.replace(models_dir / PRODUCTION_FILENAME)

    return audit, {
        "filename": PRODUCTION_FILENAME,
        "sha256": digest,
        "bytes": artifact_bytes,
        "fit_seconds": fit_seconds,
        "mean_single_prediction_ms_including_validation": prediction_ms,
        "round_trip_rows": len(probe),
    }


def optimize_models(data_path: Path, models_dir: Path, metrics_dir: Path) -> dict:
    start = perf_counter()
    training = json.loads((metrics_dir / REPORT_FILENAME).read_text(encoding="utf-8"))
    train, _ = load_reserved_split(data_path, training["dataset"])
    development, assessment = split_development(train)
    X, y = select_features_target(development)
    candidates = build_candidates(training)
    with threadpool_limits(limits=1), config_context(working_memory=WORKING_MEMORY_MIB):
        scores, folds = compare_development(
            X, y, validation_groups(development), candidates
        )
        selected = choose_candidate(scores)
        winner = next(
            candidate for candidate in candidates if candidate.name == selected
        )
        final_comparisons = {
            selected,
            "linear_pkr_baseline",
            "knn_historical_configuration",
        }
        assessment_scores = _assess(
            [
                candidate
                for candidate in candidates
                if candidate.name in final_comparisons
            ],
            development,
            assessment,
        )
        selected_assessment = assessment_scores[selected]
        if (
            selected_assessment["nonpositive_predictions"]
            or selected_assessment["nonfinite_predictions"]
        ):
            raise ValueError(
                "The selected model failed positivity checks on internal assessment."
            )
        audit, artifact = _publish(winner, train, models_dir)

    packages = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")
    versions = {"python": platform.python_version()} | {
        package: version(package) for package in packages
    }
    metadata = {
        "model": selected,
        "configuration": winner.configuration(),
        "required_input_features": list(FEATURE_COLUMNS),
        "prediction_target": "Historical residential sale listing asking price",
        "prediction_units": "PKR",
        "artifact": artifact,
        "public_release_audit": audit,
        "versions": versions,
        "training_rows": len(train),
        "internal_assessment": selected_assessment,
        "limitations": LIMITATIONS,
    }
    report = {
        "protocol": {
            "historical_benchmark": "test_evaluation.json",
            "historical_holdout_rows_excluded": training["dataset"][
                "reserved_test_rows"
            ],
            "development_rows": len(development),
            "internal_assessment_rows": len(assessment),
            "development_groups": int(validation_groups(development).nunique()),
            "internal_assessment_groups": int(validation_groups(assessment).nunique()),
            "partition_seed": ASSESSMENT_SEED,
            "development_cv": f"{CV_FOLDS}-fold GroupKFold",
            "ranking": "Mean fold RMSE among positive, public-release-eligible designs.",
            "knn_note": "The KNN configuration was inherited from Phase 6, which previously used the entire original training partition for CV.",
        },
        "dataset_sha256": training["dataset"]["sha256"],
        "development_folds": folds,
        "development_candidates": scores,
        "internal_assessment": assessment_scores,
        "production_model": metadata,
        "elapsed_seconds": perf_counter() - start,
    }
    for path, content in (
        (metrics_dir / OPTIMIZATION_REPORT, report),
        (models_dir / METADATA_FILENAME, metadata),
    ):
        path.write_text(
            json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimize positive asking-price models on training groups."
    )
    parser.add_argument(
        "--data", type=Path, default=PROCESSED_DATA_DIR / DEFAULT_CLEANED_FILENAME
    )
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    args = parser.parse_args()
    report = optimize_models(args.data, args.models_dir, args.metrics_dir)
    print(f"Selected {report['production_model']['model']}")
    print(f"Saved {args.metrics_dir / OPTIMIZATION_REPORT}")


if __name__ == "__main__":
    main()
