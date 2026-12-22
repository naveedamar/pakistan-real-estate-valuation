import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsRegressor

from src.feature_engineering import select_features_target, split_listings
from src.knn import ReusableSearchKNN
from src.train_models import REPORT_FILENAME, train_models


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_shared_neighbor_search_agrees_with_sklearn_without_ties(weights):
    X = np.array([[0.0], [2.0], [4.5], [9.0]])
    y = np.array([10.0, 20.0, 35.0, 100.0])
    probe = np.array([[1.5], [4.5], [8.8]])
    reference = KNeighborsRegressor(n_neighbors=2, weights=weights).fit(X, y)
    model = ReusableSearchKNN(n_neighbors=2, weights=weights, search_neighbors=4).fit(
        X, y
    )
    np.testing.assert_allclose(model.predict(probe), reference.predict(probe))


def test_fixed_pool_and_exact_matches_use_same_votes_as_validation():
    X = np.array([[0.0], [0.0], [0.0], [0.0], [2.0]])
    y = np.array([10.0, 20.0, 50.0, 100.0, 500.0])
    probe = np.array([[0.0]])
    fold_model = ReusableSearchKNN(n_neighbors=5, search_neighbors=5).fit(X, y)
    pool = fold_model.neighbor_pool(probe)

    for k in [2, 5]:
        final_model = ReusableSearchKNN(
            n_neighbors=k, search_neighbors=5, weights="distance"
        ).fit(X, y)
        np.testing.assert_array_equal(
            final_model.predict(probe),
            fold_model.predict_from_pool(*pool, n_neighbors=k, weights="distance"),
        )
    assert (
        fold_model.predict_from_pool(*pool, n_neighbors=5, weights="distance").item()
        == 45
    )


def _fixture_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "city": ["Karachi", "Lahore"] * 30,
            "province_name": ["Sindh", "Punjab"] * 30,
            "location": [f"Neighborhood {i}" for i in range(60)],
            "property_type": ["House", "Flat", "House"] * 20,
            "area_sqft": [1000 + 25 * i for i in range(60)],
            "latitude": 30.0,
            "longitude": 71.0,
            "bedrooms": [2, 3, 4] * 20,
            "baths": [1, 2, 2, 3, 3] * 12,
            "price": [2_000_000 + 60_000 * i for i in range(60)],
        }
    )


def test_training_only_pipeline_search_and_joblib_roundtrip(tmp_path: Path):
    data = _fixture_data()
    train, test = split_listings(data)
    # A holdout target invalid for both fitting and scoring must never be used.
    data.loc[test.index, "price"] = np.nan
    data_path = tmp_path / "listings.csv"
    data.to_csv(data_path, index=False)
    models = tmp_path / "models"
    metrics = tmp_path / "metrics"

    report = train_models(data_path, models, metrics, neighbor_counts=(3, 5))
    assert report == json.loads((metrics / REPORT_FILENAME).read_text())
    assert report["dataset"]["training_rows"] == len(train)
    assert report["dataset"]["reserved_test_rows"] == len(test)
    cv = report["cross_validation"]
    assert sum(fold["validation_rows"] for fold in cv["folds"]) == len(train)
    assert len(cv["linear_regression"]["fold_rmse_pkr"]) == len(cv["folds"]) == 5
    candidates = cv["knn_candidates"]
    assert {(row["n_neighbors"], row["weights"]) for row in candidates} == {
        (3, "uniform"),
        (3, "distance"),
        (5, "uniform"),
        (5, "distance"),
    }
    assert all(len(row["fold_rmse_pkr"]) == 5 for row in candidates)
    assert cv["best_knn"] == min(candidates, key=lambda row: row["mean_rmse_pkr"])
    assert np.isfinite(cv["linear_regression"]["mean_rmse_pkr"])

    probe, _ = select_features_target(train.head(3))
    for name, metadata in report["models"].items():
        artifact = models / metadata["filename"]
        assert artifact.stat().st_size == metadata["bytes"]
        first = joblib.load(artifact)
        second = joblib.load(artifact)
        predictions = first.predict(probe)
        assert np.isfinite(predictions).all()
        np.testing.assert_array_equal(second.predict(probe), predictions)

        feature_columns = first.named_steps["features"].named_steps["columns"]
        encoder = feature_columns.named_transformers_["neighborhood"]
        assert len(encoder.categories_[0]) == len(train)
        assert not any(
            level.endswith(f" / {location.casefold()}")
            for level in encoder.categories_[0]
            for location in test["location"]
        )
        if name == "knn_regressor":
            fitted = first.named_steps["regressor"]
            assert fitted.n_neighbors == cv["best_knn"]["n_neighbors"]
            assert fitted.weights == cv["best_knn"]["weights"]
