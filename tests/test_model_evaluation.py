import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import model_evaluation as evaluation
from src.feature_engineering import FEATURE_COLUMNS, select_features_target
from src.train_models import REPORT_FILENAME, train_models


def test_regression_metrics_use_pkr_and_squared_pkr():
    result = evaluation.regression_metrics(np.array([1, 2, 3]), np.array([2, 2, 4]))
    assert result == pytest.approx(
        {
            "mae_pkr": 2 / 3,
            "mse_pkr_squared": 2 / 3,
            "rmse_pkr": np.sqrt(2 / 3),
            "r2": 0,
        }
    )


@pytest.fixture
def inputs():
    return pd.DataFrame(
        {
            "city": ["Karachi"],
            "location": ["DHA"],
            "property_type": ["Flat"],
            "area_sqft": [1200],
            "bedrooms": [None],
            "baths": [2],
        }
    )


@pytest.mark.parametrize(
    ("column", "invalid"),
    [
        ("area_sqft", 0),
        ("area_sqft", np.inf),
        ("baths", -1),
        ("bedrooms", 1.5),
        ("baths", "unknown"),
        ("city", 123),
    ],
)
def test_prediction_validation_rejects_invalid_values(inputs, column, invalid):
    with pytest.raises(ValueError, match=column):
        evaluation.validate_prediction_inputs(inputs.assign(**{column: invalid}))


def test_prediction_validation_keeps_approved_schema(inputs):
    result = evaluation.validate_prediction_inputs(inputs.assign(price=10_000_000))
    assert tuple(result.columns) == FEATURE_COLUMNS
    assert pd.isna(result.loc[0, "bedrooms"])
    with pytest.raises(ValueError, match="area_sqft"):
        evaluation.validate_prediction_inputs(inputs.drop(columns="area_sqft"))
    with pytest.raises(ValueError, match="unique"):
        evaluation.validate_prediction_inputs(
            pd.concat([inputs, inputs[["city"]]], axis=1)
        )


@pytest.fixture(scope="module")
def trained_models(tmp_path_factory):
    root = tmp_path_factory.mktemp("evaluation")
    size = 120
    data = pd.DataFrame(
        {
            "city": ["Karachi", "Lahore"] * (size // 2),
            "province_name": ["Sindh", "Punjab"] * (size // 2),
            "location": [f"Neighborhood {i % 4}" for i in range(size)],
            "property_type": ["House", "Flat", "House"] * (size // 3),
            "area_sqft": [900 + 15 * i for i in range(size)],
            "bedrooms": [2, 3, 4, 5] * (size // 4),
            "baths": [1, 2, 2, 3, 4] * (size // 5),
            "latitude": 30.0,
            "longitude": 71.0,
            "price": [3_000_000 + i * 90_000 for i in range(size)],
        }
    )
    data_path = root / "listings.csv"
    data.to_csv(data_path, index=False)
    models_dir, metrics_dir = root / "models", root / "metrics"
    report = train_models(data_path, models_dir, metrics_dir, neighbor_counts=(3, 5))
    return root, data_path, models_dir, metrics_dir, report


def test_artifact_loading_and_release_privacy(trained_models, inputs, tmp_path):
    _, _, models, _, _ = trained_models
    linear = evaluation.load_prediction_pipeline(models / "linear_regression.joblib")
    assert evaluation.public_release_audit(linear)["eligible"]
    original = models / "knn_regressor.joblib"
    knn = evaluation.load_prediction_pipeline(original)
    assert evaluation.public_release_audit(knn)["retained_training_rows"] > 0
    with pytest.raises(ValueError, match="ineligible"):
        evaluation.export_public_model(original, tmp_path / "best.joblib", inputs)
    assert not (tmp_path / "best.joblib").exists()

    encoder = (
        linear.named_steps["features"]
        .named_steps["columns"]
        .named_transformers_["neighborhood"]
    )
    encoder.categories_[0][0] = "test@example.invalid"
    assert not evaluation.public_release_audit(linear)["eligible"]

    incompatible = tmp_path / "incompatible.joblib"
    joblib.dump({"unfitted": True}, incompatible)
    with pytest.raises(ValueError, match="pipeline"):
        evaluation.load_prediction_pipeline(incompatible)
    linear.named_steps["features"].named_steps["normalize"].feature_names_in_[0] = (
        "wrong"
    )
    joblib.dump(linear, incompatible)
    with pytest.raises(ValueError, match="incompatible feature schema"):
        evaluation.load_prediction_pipeline(incompatible)


def test_reserved_split_rejects_changed_data(trained_models, tmp_path):
    _, path, _, _, report = trained_models
    changed = tmp_path / "listings.csv"
    changed.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from the data"):
        evaluation.load_reserved_split(changed, report["dataset"])


def test_both_use_same_holdout_and_public_copy_stays_identical(
    trained_models, monkeypatch
):
    root, path, models, metrics, training = trained_models
    _, held_out = evaluation.load_reserved_split(path, training["dataset"])
    expected, _ = select_features_target(held_out)
    seen = {}
    original_predict = evaluation._predict

    def record_batch(pipeline, frame):
        if len(frame) == len(expected):
            name = type(pipeline.named_steps["regressor"]).__name__
            seen[name] = frame.index.tolist()
        return original_predict(pipeline, frame)

    # Exercise the release decision when the private candidate wins CV.
    monkeypatch.setattr(
        evaluation,
        "_cv_scores",
        lambda _: {"linear_regression": 100.0, "knn_regressor": 80.0},
    )
    monkeypatch.setattr(evaluation, "_predict", record_batch)
    report = evaluation.evaluate_models(path, models, metrics, root / "figures")
    assert seen == {
        "LinearRegression": expected.index.tolist(),
        "ReusableSearchKNN": expected.index.tolist(),
    }
    assert report["test_rows"] == len(held_out)
    assert report["cross_validation_winner"] == "knn_regressor"
    assert report["selected_public_model"] == "linear_regression"

    artifact = models / evaluation.DEPLOYMENT_FILENAME
    assert artifact.read_bytes() == (models / "linear_regression.joblib").read_bytes()
    metadata = json.loads((models / evaluation.METADATA_FILENAME).read_text())
    assert (
        metadata["artifact_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    )
    assert metadata["artifact_bytes"] == artifact.stat().st_size
    assert tuple(metadata["required_input_features"]) == FEATURE_COLUMNS
    assert (
        metadata["evaluation_metrics"]["rmse_pkr"]
        == report["models"]["linear_regression"]["rmse_pkr"]
    )
    assert (
        metadata["versions"]
        == json.loads((metrics / REPORT_FILENAME).read_text())["versions"]
    )
    original = evaluation.load_prediction_pipeline(models / "linear_regression.joblib")
    deployed = evaluation.load_prediction_pipeline(artifact)
    np.testing.assert_array_equal(
        original.predict(expected), deployed.predict(expected)
    )
    assert len(list((root / "figures").glob("*.png"))) == 5
