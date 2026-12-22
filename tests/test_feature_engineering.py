import pickle

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from sklearn.base import clone, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted, check_X_y

from src.feature_engineering import (
    FEATURE_COLUMNS,
    build_feature_pipeline,
    select_features_target,
    split_listings,
    validation_groups,
)
from src.preprocessing import listing_groups


def listing(listing_id=1, **updates):
    return {
        "property_id": listing_id,
        "location_id": listing_id,
        "city": "Karachi",
        "province_name": "Sindh",
        "location": "DHA Defence",
        "property_type": "House",
        "area_sqft": 1250.0,
        "latitude": 24.9,
        "longitude": 67.1,
        "bedrooms": 3,
        "baths": 2,
        "date_added": "2019-01-01",
        "price": 12_000_000,
        "price_per_sqft": 9600,
        "price_bin": "High",
        **updates,
    }


def test_feature_whitelist_and_target_are_separate():
    listings = pd.DataFrame([listing()])
    X, y = select_features_target(listings)
    assert tuple(X.columns) == FEATURE_COLUMNS
    assert_series_equal(y, listings["price"])
    assert {
        "property_id",
        "location_id",
        "province_name",
        "price_per_sqft",
        "price_bin",
        "latitude",
        "longitude",
        "date_added",
        "price",
    }.isdisjoint(X)
    with pytest.raises(ValueError, match="Missing modeling columns: location"):
        select_features_target(listings.drop(columns="location"))
    with pytest.raises(ValueError, match="finite and positive"):
        select_features_target(listings.assign(price=np.nan))


def test_group_split_reproducible_and_target_independent():
    listings = pd.DataFrame(
        [
            listing(i, area_sqft=1000 + 50 * (i // 2), price=1_000_000 + i)
            for i in range(40)
        ]
    )
    train, test = split_listings(listings)
    repeated_train, repeated_test = split_listings(listings)
    assert_frame_equal(train, repeated_train)
    assert_frame_equal(test, repeated_test)
    assert len(test) == 8
    assert set(train.index).isdisjoint(test.index)
    assert len(train) + len(test) == len(listings)
    assert set(validation_groups(train)).isdisjoint(validation_groups(test))

    changed = listings.assign(price=-1, price_per_sqft=0, date_added="2019-02-01")
    _, changed_test = split_listings(changed)
    assert test.index.equals(changed_test.index)
    assert validation_groups(listings.iloc[:2]).nunique() == 1
    assert listing_groups(listings.iloc[:2]).nunique() == 2
    with pytest.raises(ValueError, match="two distinct listing groups"):
        split_listings(listings.iloc[:2])


def test_numeric_medians_and_scaling_preserve_plot_room_counts():
    train = pd.DataFrame(
        [
            listing(1, area_sqft=1000, bedrooms=2, baths=1),
            listing(2, area_sqft=3000, bedrooms=4, baths=3),
            listing(
                3,
                area_sqft=None,
                bedrooms=99,
                baths=99,
                property_type=" Residential Plot ",
            ),
            listing(
                4, area_sqft=np.inf, bedrooms=None, baths=None, property_type="Flat"
            ),
        ]
    )
    X, _ = select_features_target(train)
    pipeline = build_feature_pipeline()
    transformed = pipeline.fit_transform(X)
    values = transformed.toarray()[:, :3]
    np.testing.assert_allclose(values.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(values.std(axis=0), 1)

    numeric = pipeline.named_steps["columns"].named_transformers_["numeric"]
    assert numeric.named_steps["prepare"].params_.numeric_medians == {
        "area_sqft": 2000,
        "bedrooms": 3,
        "baths": 2,
    }
    np.testing.assert_allclose(
        numeric.named_steps["scale"].inverse_transform(values),
        [
            [np.log1p(1000), 2, 1],
            [np.log1p(3000), 4, 3],
            [np.log1p(2000), 0, 0],
            [np.log1p(2000), 3, 2],
        ],
    )
    np.testing.assert_array_equal(
        pipeline.get_feature_names_out()[:3],
        ["numeric__log_area_sqft", "numeric__bedrooms", "numeric__baths"],
    )


def test_unseen_categories_sizes_and_serialization():
    rows = (
        [listing(i, city="Karachi") for i in range(25)]
        + [listing(i, city="Lahore") for i in range(25, 50)]
        + [listing(51, city="Lahore", location="Sparse locality")]
    )
    X, _ = select_features_target(pd.DataFrame(rows))
    raw_test = pd.DataFrame(
        [
            listing(52, city="  LAHORE ", location="DHA   Defence"),
            listing(
                53, city="Lahore", location="New locality", property_type="New type"
            ),
            listing(
                54,
                city=None,
                location=None,
                property_type=None,
                bedrooms=None,
                baths=None,
            ),
        ]
    )
    held_out, _ = select_features_target(raw_test)
    pipeline = build_feature_pipeline().fit(X)
    output = pipeline.transform(held_out)
    names = list(pipeline.get_feature_names_out())
    assert output.format == "csr"
    assert output.shape == (3, len(names))
    assert output.shape[1] == pipeline.transform(X).shape[1]
    assert np.isfinite(output.data).all()
    assert output[0, names.index("neighborhood__location_lahore / dha defence")] == 1
    assert output[0, names.index("neighborhood__location_karachi / dha defence")] == 0
    assert output[1, names.index("neighborhood__location_infrequent_sklearn")] == 1
    assert output[1, names.index("category__property_type_house")] == 0
    assert not any("new locality" in feature for feature in names)
    restored = pickle.loads(pickle.dumps(pipeline))
    assert (restored.transform(held_out) != output).nnz == 0


def test_neighborhood_width_is_capped():
    X, _ = select_features_target(
        pd.DataFrame(
            [
                listing(i * 20 + j, location=f"Neighborhood {i}")
                for i in range(150)
                for j in range(20)
            ]
        )
    )
    pipeline = build_feature_pipeline().fit(X)
    names = pipeline.get_feature_names_out()
    assert sum(name.startswith("neighborhood__") for name in names) == 128


@pytest.mark.parametrize("regressor", [LinearRegression(), KNeighborsRegressor()])
def test_fold_local_fitting_and_regressor_input_contract(regressor):
    data = pd.DataFrame(
        [
            listing(
                i,
                area_sqft=1100 + 100 * i,
                location=f"Locality {i}",
                property_type="House" if i % 2 == 0 else "Flat",
            )
            for i in range(10)
        ]
    )
    X, y = select_features_target(data)
    candidate = Pipeline([("features", build_feature_pipeline()), ("model", regressor)])
    groups = validation_groups(data)
    assert is_regressor(candidate)
    if hasattr(regressor, "__sklearn_tags__"):
        assert regressor.__sklearn_tags__().input_tags.sparse
    for train_rows, val_rows in GroupKFold(n_splits=5).split(X, groups=groups):
        fold = clone(candidate)
        feature_steps = fold.named_steps["features"]
        assert set(groups.iloc[train_rows]).isdisjoint(groups.iloc[val_rows])
        with pytest.raises(NotFittedError):
            check_is_fitted(feature_steps)
        train_matrix = feature_steps.fit_transform(
            X.iloc[train_rows], y.iloc[train_rows]
        )
        val_matrix = feature_steps.transform(X.iloc[val_rows])
        assert train_matrix.format == val_matrix.format == "csr"
        check_X_y(train_matrix, y.iloc[train_rows], accept_sparse="csr", y_numeric=True)
        assert train_matrix.shape[1] == val_matrix.shape[1]
        learned = feature_steps.named_steps["columns"].named_transformers_["numeric"]
        assert learned.named_steps["prepare"].params_.numeric_medians["area_sqft"] == (
            X.iloc[train_rows]["area_sqft"].median()
        )
        with pytest.raises(NotFittedError):
            check_is_fitted(fold.named_steps["model"])


def test_numeric_fallback_has_stable_width():
    X, _ = select_features_target(
        pd.DataFrame(
            [
                listing(1, bedrooms=None, baths=None),
                listing(2, property_type="Residential Plot", bedrooms=None, baths=None),
            ]
        )
    )
    features = build_feature_pipeline().fit(X)
    assert np.isfinite(features.transform(X).toarray()).all()
    with pytest.raises(ValueError, match="usable training area"):
        build_feature_pipeline().fit(X.assign(area_sqft=0))


def test_feature_fit_ignores_target_values_and_excluded_columns():
    listings = pd.DataFrame([listing(), listing(2, property_type="Flat")])
    X, y = select_features_target(listings)
    original = build_feature_pipeline()
    expected = original.fit_transform(X, y)
    changed = build_feature_pipeline()
    actual = changed.fit_transform(listings.assign(price=-1, price_bin="Low"), -y)
    np.testing.assert_array_equal(
        changed.get_feature_names_out(), original.get_feature_names_out()
    )
    assert (expected != actual).nnz == 0
