from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import (
    ROOM_COLUMNS,
    apply_fitted_preprocessing,
    fit_preprocessing_params,
    listing_groups,
)

CATEGORICAL_FEATURES = ("city", "location", "property_type")
NUMERICAL_FEATURES = ("area_sqft", *ROOM_COLUMNS)
FEATURE_COLUMNS = (*CATEGORICAL_FEATURES, *NUMERICAL_FEATURES)
TARGET_COLUMN = "price"


def validation_groups(listings: pd.DataFrame) -> pd.Series:
    """Group matching listing attributes even when the location IDs differ."""
    return listing_groups(listings, include_location_id=False)


def split_listings(listings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a reproducible grouped split close to 80/20 by row count."""
    groups = validation_groups(listings)
    if groups.nunique() < 2:
        raise ValueError("The split requires at least two distinct listing groups.")

    splitter = GroupShuffleSplit(n_splits=10, test_size=0.20, random_state=42)
    # Compare only partition sizes because groups can contain different row counts.
    train_rows, test_rows = min(
        splitter.split(listings, groups=groups),
        key=lambda split: abs(len(split[1]) - len(listings) * 0.20),
    )
    return listings.iloc[train_rows].copy(), listings.iloc[test_rows].copy()


def select_features_target(listings: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select the inference inputs and separate the asking price in PKR."""
    required = (*FEATURE_COLUMNS, TARGET_COLUMN)
    missing = [column for column in required if column not in listings]
    if missing:
        raise ValueError(f"Missing modeling columns: {', '.join(missing)}")
    target = pd.to_numeric(listings[TARGET_COLUMN], errors="coerce")
    if not (np.isfinite(target) & target.gt(0)).fillna(False).all():
        raise ValueError("The asking price must be finite and positive for every row.")
    return listings[list(FEATURE_COLUMNS)].copy(), target.copy()


def _normalize_features(inputs: pd.DataFrame) -> pd.DataFrame:
    data = inputs[list(FEATURE_COLUMNS)].copy()
    for column in CATEGORICAL_FEATURES:
        text = data[column].astype("string").str.strip().str.casefold()
        data[column] = text.str.replace(r"\s+", " ", regex=True).replace("", pd.NA)
    data["location"] = data["city"].str.cat(data["location"], sep=" / ")
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].fillna("<missing>")

    area = pd.to_numeric(data["area_sqft"], errors="coerce")
    data["area_sqft"] = area.where(np.isfinite(area) & area.gt(0))
    return data


def _normalized_feature_names(_transformer, _input_features) -> np.ndarray:
    return np.asarray(FEATURE_COLUMNS, dtype=object)


class ListingNumericTransformer(TransformerMixin, BaseEstimator):
    """Reuse the Phase 3 medians and structural plot zeros, then log-transform area."""

    def fit(self, X: pd.DataFrame, y=None):
        self.params_ = fit_preprocessing_params(
            X, numeric_cols=NUMERICAL_FEATURES, categorical_cols=(), iqr_columns=()
        )
        if "area_sqft" not in self.params_.numeric_medians:
            raise ValueError("At least one usable training area is required.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "params_")
        data = apply_fitted_preprocessing(X, self.params_)[list(NUMERICAL_FEATURES)]
        # If a fold has no observed room count, preserve width with a zero fallback.
        data = data.fillna(0.0).rename(columns={"area_sqft": "log_area_sqft"})
        data["log_area_sqft"] = np.log1p(data["log_area_sqft"])
        return data

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(("log_area_sqft", *ROOM_COLUMNS), dtype=object)


def build_feature_pipeline() -> Pipeline:
    """Build an unfitted preprocessor for cleaned listings or inference inputs."""
    numerical = Pipeline(
        [
            ("prepare", ListingNumericTransformer()),
            ("scale", StandardScaler()),
        ]
    )
    columns = ColumnTransformer(
        [
            ("numeric", numerical, [*NUMERICAL_FEATURES, "property_type"]),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                ["city", "property_type"],
            ),
            (
                "neighborhood",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=20,
                    max_categories=128,
                ),
                ["location"],
            ),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline(
        [
            (
                "normalize",
                FunctionTransformer(
                    _normalize_features, feature_names_out=_normalized_feature_names
                ),
            ),
            ("columns", columns),
        ]
    )
