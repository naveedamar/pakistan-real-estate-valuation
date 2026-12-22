from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data_loader import PROJECT_ROOT
from src.feature_engineering import (
    build_feature_pipeline,
    select_features_target,
    split_listings,
    validation_groups,
)
from src.knn import ReusableSearchKNN
from src.preprocessing import DEFAULT_CLEANED_FILENAME, PROCESSED_DATA_DIR

NEIGHBOR_COUNTS = (3, 5, 7, 9, 11, 15, 21, 31)
WEIGHT_OPTIONS = ("uniform", "distance")
CV_FOLDS = 5
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
REPORT_FILENAME = "training_cv.json"
WORKING_MEMORY_MIB = 64


def _rmse_summary(fold_scores: list[float]) -> dict:
    return {
        "fold_rmse_pkr": fold_scores,
        "mean_rmse_pkr": float(np.mean(fold_scores)),
        "std_rmse_pkr": float(np.std(fold_scores)),
    }


def cross_validate_models(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    neighbor_counts: tuple[int, ...] = NEIGHBOR_COUNTS,
) -> dict:
    """Compare both regressors using the same five group-disjoint folds."""
    splitter = GroupKFold(n_splits=CV_FOLDS)
    search_neighbors = max(neighbor_counts)
    candidates = [(k, weights) for k in neighbor_counts for weights in WEIGHT_OPTIONS]
    knn_scores = {candidate: [] for candidate in candidates}
    linear_scores, folds = [], []

    for fold, (fit_rows, validation_rows) in enumerate(
        splitter.split(X, groups=groups), 1
    ):
        if len(fit_rows) < search_neighbors:
            raise ValueError(f"Fold {fold} has fewer training rows than the largest K.")

        features = build_feature_pipeline()
        prices = y.iloc[fit_rows]
        actual = y.iloc[validation_rows]

        start = perf_counter()
        fit_matrix = features.fit_transform(X.iloc[fit_rows])
        validation_matrix = features.transform(X.iloc[validation_rows])
        feature_seconds = perf_counter() - start

        start = perf_counter()
        linear = LinearRegression().fit(fit_matrix, prices)
        linear_fit_seconds = perf_counter() - start
        linear_scores.append(
            root_mean_squared_error(actual, linear.predict(validation_matrix))
        )

        start = perf_counter()
        knn = ReusableSearchKNN(
            n_neighbors=search_neighbors, search_neighbors=search_neighbors
        ).fit(fit_matrix, prices)
        knn_fit_seconds = perf_counter() - start

        start = perf_counter()
        pool = knn.neighbor_pool(validation_matrix)
        knn_search_seconds = perf_counter() - start

        for k, weights in candidates:
            prediction = knn.predict_from_pool(*pool, n_neighbors=k, weights=weights)
            knn_scores[k, weights].append(root_mean_squared_error(actual, prediction))

        folds.append(
            {
                "fold": fold,
                "fit_rows": len(fit_rows),
                "validation_rows": len(validation_rows),
                "encoded_columns": fit_matrix.shape[1],
                "feature_seconds": feature_seconds,
                "linear_fit_seconds": linear_fit_seconds,
                "knn_fit_seconds": knn_fit_seconds,
                "knn_search_seconds": knn_search_seconds,
            }
        )
        print(
            f"Fold {fold}/{CV_FOLDS}: {len(fit_rows):,} fit, "
            f"{len(validation_rows):,} validation, "
            f"{knn_search_seconds:.1f}s neighbor search",
            flush=True,
        )

    results = [
        {"n_neighbors": k, "weights": weights, **_rmse_summary(knn_scores[k, weights])}
        for k, weights in candidates
    ]
    results.sort(key=lambda result: result["mean_rmse_pkr"])
    return {
        "folds": folds,
        "linear_regression": _rmse_summary(linear_scores),
        "knn_candidates": results,
        "best_knn": results[0],
    }


def _design_diagnostics(features: Pipeline, X: pd.DataFrame) -> dict:
    matrix = features.transform(X)
    products = matrix.T @ matrix
    if hasattr(products, "toarray"):
        products = products.toarray()

    # Only the small Gram matrix is dense, including the intercept.
    sums = np.asarray(matrix.sum(axis=0)).ravel()
    gram = np.empty((matrix.shape[1] + 1, matrix.shape[1] + 1))
    gram[0, 0] = matrix.shape[0]
    gram[0, 1:] = gram[1:, 0] = sums
    gram[1:, 1:] = products
    rank = int(np.linalg.matrix_rank(gram, hermitian=True))
    names = list(features.get_feature_names_out())
    bedrooms = names.index("numeric__bedrooms")
    bathrooms = names.index("numeric__baths")
    scale = np.sqrt(products[bedrooms, bedrooms] * products[bathrooms, bathrooms])
    if hasattr(matrix, "indptr"):
        matrix_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    else:
        matrix_bytes = matrix.nbytes
    return {
        "encoded_columns": matrix.shape[1],
        "matrix_format": getattr(matrix, "format", "dense"),
        "matrix_bytes": matrix_bytes,
        "equivalent_dense_bytes": matrix.shape[0]
        * matrix.shape[1]
        * matrix.dtype.itemsize,
        "design_columns_with_intercept": len(gram),
        "estimated_rank_with_intercept": rank,
        "bedrooms_baths_pearson": float(products[bedrooms, bathrooms] / scale)
        if scale > 0
        else None,
    }


def _save_pipeline(
    pipeline: Pipeline, path: Path, X: pd.DataFrame, y: pd.Series
) -> dict:
    start = perf_counter()
    pipeline.fit(X, y)
    fit_seconds = perf_counter() - start

    probe = X.head(32)
    prediction = pipeline.predict(probe)
    if not np.isfinite(prediction).all():
        raise ValueError(f"{path.name} produced non-finite predictions.")

    joblib.dump(pipeline, path, compress=3)
    loaded = joblib.load(path)
    np.testing.assert_array_equal(loaded.predict(probe), prediction)
    return {
        "filename": path.name,
        "bytes": path.stat().st_size,
        "fit_seconds_including_preprocessing": fit_seconds,
        "roundtrip_prediction_rows": len(probe),
    }


def train_models(
    data_path: Path,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    *,
    neighbor_counts: tuple[int, ...] = NEIGHBOR_COUNTS,
) -> dict:
    start = perf_counter()
    with data_path.open("rb") as data_file:
        data_hash = hashlib.file_digest(data_file, "sha256").hexdigest()
        data_file.seek(0)
        listings = pd.read_csv(data_file)
    train, test = split_listings(listings)
    groups = validation_groups(train)
    test_groups = validation_groups(test)
    if set(groups).intersection(test_groups):
        raise ValueError("Training and test listing groups overlap.")
    X, y = select_features_target(train)

    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (
        threadpool_limits(limits=1),
        config_context(working_memory=WORKING_MEMORY_MIB),
        TemporaryDirectory(dir=models_dir) as staging_dir,
    ):
        cv_start = perf_counter()
        cv = cross_validate_models(X, y, groups, neighbor_counts)
        cv_seconds = perf_counter() - cv_start
        best = cv["best_knn"]
        linear = Pipeline(
            [("features", build_feature_pipeline()), ("regressor", LinearRegression())]
        )
        knn = Pipeline(
            [
                ("features", build_feature_pipeline()),
                (
                    "regressor",
                    ReusableSearchKNN(
                        n_neighbors=best["n_neighbors"],
                        weights=best["weights"],
                        search_neighbors=max(neighbor_counts),
                    ),
                ),
            ]
        )
        staging = Path(staging_dir)
        linear_path = staging / "linear_regression.joblib"
        knn_path = staging / "knn_regressor.joblib"
        linear_artifact = _save_pipeline(linear, linear_path, X, y)
        knn_artifact = _save_pipeline(knn, knn_path, X, y)
        design = _design_diagnostics(linear.named_steps["features"], X)
        for path in (linear_path, knn_path):
            path.replace(models_dir / path.name)

    packages = ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")
    report = {
        "dataset": {
            "filename": data_path.name,
            "sha256": data_hash,
            "training_rows": len(train),
            "reserved_test_rows": len(test),
            "training_groups": int(groups.nunique()),
            "reserved_test_groups": int(test_groups.nunique()),
            "outer_split_seed": 42,
        },
        "versions": {"python": platform.python_version()}
        | {name: version(name) for name in packages},
        "resources": {"native_threads": 1, "working_memory_mib": WORKING_MEMORY_MIB},
        "cross_validation": {
            "splitter": "GroupKFold",
            "fold_count": CV_FOLDS,
            "selection_metric": "mean fold RMSE in PKR",
            "seconds": cv_seconds,
            **cv,
        },
        "models": {
            "linear_regression": {
                "config": linear.named_steps["regressor"].get_params(),
                **linear_artifact,
            },
            "knn_regressor": {
                "config": knn.named_steps["regressor"].get_params(),
                "algorithm": "brute",
                "metric": "euclidean",
                **knn_artifact,
            },
        },
        "training_design": design,
        "total_seconds": perf_counter() - start,
    }
    (metrics_dir / REPORT_FILENAME).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and cross-validate both regressors."
    )
    parser.add_argument(
        "--data", type=Path, default=PROCESSED_DATA_DIR / DEFAULT_CLEANED_FILENAME
    )
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    args = parser.parse_args()
    report = train_models(args.data, args.models_dir, args.metrics_dir)
    cv = report["cross_validation"]
    print(
        f"Linear regression mean CV RMSE: PKR {cv['linear_regression']['mean_rmse_pkr']:,.0f}"
    )
    best = cv["best_knn"]
    print(
        f"KNN (K={best['n_neighbors']}, {best['weights']}) mean CV RMSE: "
        f"PKR {best['mean_rmse_pkr']:,.0f}"
    )
    print(f"Saved training report to {args.metrics_dir / REPORT_FILENAME}")


if __name__ == "__main__":
    main()
