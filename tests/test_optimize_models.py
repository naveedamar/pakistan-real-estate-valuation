import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src import optimize_models as optimization
from src.feature_engineering import (
    select_features_target,
    split_listings,
    validation_groups,
)
from src.prediction import (
    METADATA_FILENAME,
    audit_optimized_model,
    load_production_model,
    predict_prices,
)
from src.train_models import train_models


@pytest.fixture(scope="module")
def listings():
    count = 160
    return pd.DataFrame(
        {
            "city": ["Karachi", "Lahore"] * (count // 2),
            "province_name": ["Sindh", "Punjab"] * (count // 2),
            "location": [f"Neighborhood {i % 10}" for i in range(count)],
            "property_type": ["House", "Flat"] * (count // 2),
            "latitude": 30.0,
            "longitude": 71.0,
            "area_sqft": [900 + 20 * i for i in range(count)],
            "bedrooms": [2, 3, 4, 5] * (count // 4),
            "baths": [1, 2, 3, 4] * (count // 4),
            "price": [3_000_000 * np.exp(i / 70) for i in range(count)],
        }
    )


def test_development_assessment_is_group_disjoint_and_reproducible(listings):
    train, exposed = split_listings(listings)
    development, assessment = optimization.split_development(train)
    repeat_development, repeat_assessment = optimization.split_development(train)
    assert development.index.equals(repeat_development.index)
    assert assessment.index.equals(repeat_assessment.index)
    assert set(validation_groups(development)).isdisjoint(validation_groups(assessment))
    assert set(train.index) == set(development.index) | set(assessment.index)
    assert set(exposed.index).isdisjoint(assessment.index)


@pytest.fixture
def fitted_log_pipeline(listings):
    X, y = select_features_target(listings)
    candidate = optimization.Candidate(
        "test_log_linear",
        TransformedTargetRegressor(
            regressor=LinearRegression(), func=np.log, inverse_func=np.exp
        ),
        positive=True,
    )
    return candidate.pipeline().fit(X, y), X.head(4)


def test_log_link_predicts_positive_prices_with_supported_missing_rooms(
    fitted_log_pipeline,
):
    pipeline, inputs = fitted_log_pipeline
    predictions = predict_prices(
        pipeline, inputs.assign(bedrooms=None, location="Unseen locality")
    )
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"area_sqft": None}, "measured property area"),
        ({"area_sqft": -5}, "area_sqft"),
        ({"area_sqft": True}, "numerical values"),
        ({"baths": 30}, "above 20"),
        ({"city": "Unseen city"}, "observed city"),
        ({"property_type": "Residential Plot"}, "observed property type"),
    ],
)
def test_production_rejects_invalid_or_unsupported_inputs(
    fitted_log_pipeline, updates, message
):
    pipeline, inputs = fitted_log_pipeline
    with pytest.raises(ValueError, match=message):
        predict_prices(pipeline, inputs.assign(**updates))


@pytest.mark.parametrize("invalid", [-1, 0, np.inf, np.nan])
def test_production_refuses_invalid_model_outputs_without_substitution(
    fitted_log_pipeline, monkeypatch, invalid
):
    pipeline, inputs = fitted_log_pipeline
    monkeypatch.setattr(pipeline, "predict", lambda frame: np.full(len(frame), invalid))
    with pytest.raises(ValueError, match="finite, positive"):
        predict_prices(pipeline, inputs)


def test_log_release_audit_rejects_unexpected_row_storage(fitted_log_pipeline):
    pipeline, _ = fitted_log_pipeline
    features, estimator = (
        pipeline.named_steps["features"],
        pipeline.named_steps["regressor"],
    )
    assert audit_optimized_model(features, estimator)["eligible"]
    estimator.regressor_.hidden_training_rows_ = np.zeros((3, 4))
    assert not audit_optimized_model(features, estimator)["eligible"]


def test_gamma_release_audit_checks_aggregated_tree_leaves(listings):
    X, y = select_features_target(listings)
    candidate = optimization.Candidate(
        "test_gamma",
        HistGradientBoostingRegressor(
            loss="gamma", early_stopping=False, max_iter=2, min_samples_leaf=40
        ),
        positive=True,
        dense=True,
    )
    model = candidate.pipeline().fit(X, y)
    audit = audit_optimized_model(
        model.named_steps["features"], model.named_steps["regressor"]
    )
    assert audit["eligible"]
    assert audit["retained_training_rows"] == 0
    assert audit["trees"] == 2
    assert audit["smallest_leaf_rows"] >= 40


def test_high_value_summary_reports_bias_in_original_pkr():
    actual = np.array([1e6, 5e7, 8e7, 1e8, 2e8])
    estimate = np.array([2e6, 4e7, 9e7, 1.1e8, 1.1e8])
    high = optimization.summarize_predictions(actual, estimate)["high_value_bands"]
    assert high["5_crore_and_above"]["rows"] == 4
    assert high["10_crore_and_above"]["rows"] == 2
    assert high["10_crore_and_above"]["mean_error_pkr"] == -40_000_000
    assert high["10_crore_and_above"]["underestimated_fraction"] == 0.5


def test_optimization_never_scores_exposed_test_and_serializes_public_pipeline(
    listings, tmp_path, monkeypatch
):
    _, exposed = split_listings(listings)
    data = listings.copy()
    data.loc[exposed.index, "price"] = np.nan
    path = tmp_path / "listings.csv"
    data.to_csv(path, index=False)
    metrics_dir, models_dir = tmp_path / "metrics", tmp_path / "models"
    train_models(path, models_dir, metrics_dir, neighbor_counts=(3, 5))
    before = (metrics_dir / optimization.REPORT_FILENAME).read_bytes()
    original_builder = optimization.build_candidates

    def quick_candidates(training_report):
        candidates = original_builder(training_report)
        for candidate in candidates:
            if candidate.dense:
                estimator = candidate.estimator
                model = (
                    estimator.regressor
                    if isinstance(estimator, TransformedTargetRegressor)
                    else estimator
                )
                model.set_params(max_iter=4)
        return candidates

    monkeypatch.setattr(optimization, "build_candidates", quick_candidates)
    report = optimization.optimize_models(path, models_dir, metrics_dir)
    assert report["protocol"]["historical_holdout_rows_excluded"] == len(exposed)
    assert (metrics_dir / optimization.REPORT_FILENAME).read_bytes() == before
    assert (
        report["development_candidates"]["knn_historical_configuration"][
            "public_release_audit"
        ]["eligible"]
        is False
    )
    metadata = json.loads((models_dir / METADATA_FILENAME).read_text())
    assert metadata["public_release_audit"]["eligible"]
    assert metadata["internal_assessment"]["nonpositive_predictions"] == 0
    artifact = models_dir / metadata["artifact"]["filename"]
    assert (
        hashlib.sha256(artifact.read_bytes()).hexdigest()
        == metadata["artifact"]["sha256"]
    )
    model = load_production_model(artifact)
    probe, _ = select_features_target(listings.head(4))
    np.testing.assert_array_equal(predict_prices(model, probe), model.predict(probe))
