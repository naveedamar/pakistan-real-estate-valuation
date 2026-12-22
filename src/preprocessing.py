from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from src.data_loader import (
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REQUIRED_RAW_COLUMNS,
    download_raw_dataset,
    load_raw_dataset,
    parse_area,
    require_raw_columns,
)

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_CLEANED_FILENAME = "cleaned_properties.csv"

SQFT_PER_MARLA = 272.25
SQFT_PER_UNIT = {
    "marla": SQFT_PER_MARLA,
    "kanal": 20 * SQFT_PER_MARLA,
    "sqyd": 9.0,
    "sqft": 1.0,
    "sqm": 1 / 0.3048**2,
    "acre": 43560.0,
}

PLOT_PROPERTY_TYPES = {"residential plot"}
RESIDENTIAL_PROPERTY_TYPES = PLOT_PROPERTY_TYPES | {
    "house",
    "flat",
    "upper portion",
    "lower portion",
    "room",
    "farm house",
    "penthouse",
}
ROOM_COLUMNS = ("bedrooms", "baths")
COORDINATE_BOUNDS = {"latitude": (23.5, 37.5), "longitude": (60.5, 77.5)}
CATEGORICAL_COLUMNS = ("city", "province_name", "location", "property_type")
NUMERIC_COLUMNS = (*ROOM_COLUMNS, *COORDINATE_BOUNDS)
LISTING_ATTRIBUTES = (
    "location_id",
    "property_type",
    "location",
    "city",
    "province_name",
    "latitude",
    "longitude",
    "baths",
    "bedrooms",
    "area_sqft",
)
OutlierMode = Literal["filter", "clip", "flag", "none"]


@dataclass(frozen=True)
class IQRBounds:
    q1: float
    q3: float
    iqr: float
    lower: float
    upper: float
    multiplier: float


@dataclass(frozen=True)
class PreprocessingParams:
    numeric_medians: dict[str, float] = field(default_factory=dict)
    categorical_modes: dict[str, str] = field(default_factory=dict)
    iqr_bounds: dict[str, IQRBounds] = field(default_factory=dict)
    city_coord_medians: dict[str, dict[str, float]] = field(default_factory=dict)


def _finite_numeric(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(np.isfinite(numeric))


def _is_plot(df: pd.DataFrame) -> pd.Series:
    if "property_type" not in df:
        return pd.Series(False, index=df.index)
    return df["property_type"].str.casefold().isin(PLOT_PROPERTY_TYPES)


def clean_raw_dataset(
    df: pd.DataFrame,
    drop_reposted: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, str | int]]]:
    """Clean raw listings without fitting statistics across rows."""
    require_raw_columns(df)
    audit = []

    def record(step: str, before: int, after: int) -> None:
        audit.append(
            {
                "step": step,
                "rows_before": before,
                "rows_after": after,
                "rows_removed": before - after,
            }
        )

    out = df.loc[:, list(REQUIRED_RAW_COLUMNS)].drop_duplicates(ignore_index=True)
    record("remove_exact_duplicates", len(df), len(out))

    for column in (*CATEGORICAL_COLUMNS, "purpose"):
        text = out[column].astype("string").str.strip()
        text = text.str.replace(r"\s+", " ", regex=True).str.casefold()
        out[column] = text.mask(text.eq(""))

    before = len(out)
    sale = out["purpose"].eq("for sale")
    residential = out["property_type"].isin(RESIDENTIAL_PROPERTY_TYPES)
    out = out.loc[sale & residential].copy()
    record("filter_residential_for_sale", before, len(out))
    for column in ("city", "province_name", "property_type", "purpose"):
        out[column] = out[column].str.title()

    before = len(out)
    area, unit = parse_area(out["area"])
    unit_key = unit.str.casefold().str.replace(r"[.\s]+", "", regex=True)
    out["area_sqft"] = _finite_numeric(area * unit_key.map(SQFT_PER_UNIT))
    out["area_marla"] = out["area_sqft"] / SQFT_PER_MARLA
    out["area_unit"] = unit_key
    out["price"] = _finite_numeric(out["price"])
    out = out.loc[out["price"].gt(0) & out["area_sqft"].gt(0)].copy()
    record("filter_invalid_price_and_area", before, len(out))

    plots = _is_plot(out)
    for column in ROOM_COLUMNS:
        counts = _finite_numeric(out[column]).astype(float)
        valid = counts.gt(0) & counts.mod(1).eq(0)
        if column == "baths":
            valid &= counts.le(20)  # The source includes a 403-bath entry.
        out[column] = counts.where(valid).mask(plots, 0)

    for column, bounds in COORDINATE_BOUNDS.items():
        coords = _finite_numeric(out[column])
        out[column] = coords.where(coords.between(*bounds))
    # Keep coordinate pairs together so an imputed pair comes from one group.
    missing_coordinates = out[list(COORDINATE_BOUNDS)].isna().any(axis=1)
    out.loc[missing_coordinates, list(COORDINATE_BOUNDS)] = np.nan

    dates = pd.to_datetime(out["date_added"], format="%m-%d-%Y", errors="coerce")
    iso_dates = pd.to_datetime(out["date_added"], format="%Y-%m-%d", errors="coerce")
    out["date_added"] = dates.fillna(iso_dates).dt.strftime("%Y-%m-%d")

    before = len(out)
    known_ids = out["property_id"].notna()
    out = out.loc[~(known_ids & out["property_id"].duplicated())]
    record("remove_repeated_property_ids", before, len(out))

    if drop_reposted:
        before = len(out)
        # A match across dates can be a different property with the same attributes.
        signature = [*LISTING_ATTRIBUTES, "price", "date_added"]
        listings = out[signature].assign(area_sqft=out["area_sqft"].round(6))
        out = out.loc[~listings.duplicated()]
        record("remove_reposted_duplicates", before, len(out))

    return out.reset_index(drop=True), audit


def listing_groups(df: pd.DataFrame, *, include_location_id: bool = True) -> pd.Series:
    """Keep possible reposts together during splitting and cross-validation."""
    columns = list(LISTING_ATTRIBUTES)
    if not include_location_id:
        columns.remove("location_id")
    attributes = df[columns].assign(area_sqft=df["area_sqft"].round(6))
    return pd.util.hash_pandas_object(attributes, index=False)


def compute_iqr_bounds(series: pd.Series, multiplier: float = 1.5) -> IQRBounds:
    if not isfinite(multiplier) or multiplier < 0:
        raise ValueError("IQR multiplier must be finite and non-negative.")
    values = _finite_numeric(series).dropna()
    if values.empty:
        raise ValueError("Cannot compute IQR bounds without finite values.")
    q1, q3 = (float(value) for value in values.quantile([0.25, 0.75]))
    iqr = q3 - q1
    return IQRBounds(
        q1, q3, iqr, q1 - multiplier * iqr, q3 + multiplier * iqr, multiplier
    )


def fit_preprocessing_params(
    train_df: pd.DataFrame,
    numeric_cols: Sequence[str] = NUMERIC_COLUMNS,
    categorical_cols: Sequence[str] = CATEGORICAL_COLUMNS,
    iqr_columns: Sequence[str] = ("price", "area_sqft"),
    iqr_multiplier: float = 1.5,
) -> PreprocessingParams:
    """Fit medians, modes and Tukey fences on the current training fold."""
    if train_df.empty:
        raise ValueError("Cannot fit preprocessing on an empty training set.")
    if "price" in numeric_cols or "price" in categorical_cols:
        raise ValueError("Price is the target and cannot be imputed.")
    plots = _is_plot(train_df)
    medians = {}
    for column in numeric_cols:
        if column in train_df:
            values = _finite_numeric(train_df[column])
            if column in ROOM_COLUMNS:
                values = values.loc[~plots & values.gt(0)]
            median = values.median() if values.notna().any() else np.nan
            if pd.notna(median):
                medians[column] = float(median)

    modes = {}
    for column in categorical_cols:
        if column in train_df:
            values = train_df[column].mode()
            modes[column] = str(values.iloc[0]) if not values.empty else "Unknown"

    city_medians = {}
    if "city" in train_df:
        for column in COORDINATE_BOUNDS:
            if column in medians:
                coords = _finite_numeric(train_df[column])
                grouped = coords.groupby(train_df["city"]).median().dropna()
                city_medians[column] = grouped.to_dict()

    bounds = {
        column: compute_iqr_bounds(train_df[column], multiplier=iqr_multiplier)
        for column in iqr_columns
        if column in train_df
    }
    return PreprocessingParams(medians, modes, bounds, city_medians)


def apply_fitted_preprocessing(
    df: pd.DataFrame,
    params: PreprocessingParams,
    outlier_mode: OutlierMode = "none",
    *,
    treat_price: bool = False,
) -> pd.DataFrame:
    """Apply fitted statistics. Enable price treatment only on training data."""
    if outlier_mode not in {"none", "filter", "clip", "flag"}:
        raise ValueError(f"Unsupported outlier mode: {outlier_mode}")

    out = df.copy()
    plots = _is_plot(out)
    for column in dict.fromkeys((*params.numeric_medians, *ROOM_COLUMNS)):
        if column not in out:
            continue
        values = _finite_numeric(out[column]).astype(float)
        if column in ROOM_COLUMNS:
            values = values.where(values.gt(0)).mask(plots, 0)
        if column in params.city_coord_medians and "city" in out:
            values = values.fillna(out["city"].map(params.city_coord_medians[column]))
        if column in params.numeric_medians:
            values = values.fillna(params.numeric_medians[column])
        out[column] = values

    for column, mode in params.categorical_modes.items():
        if column in out:
            out[column] = out[column].fillna(mode)

    if outlier_mode == "none":
        return out.reset_index(drop=True)

    keep = pd.Series(True, index=out.index)
    for column, bounds in params.iqr_bounds.items():
        if column not in out or (column == "price" and not treat_price):
            continue
        values = _finite_numeric(out[column])
        outside = values.lt(bounds.lower) | values.gt(bounds.upper)
        if outlier_mode == "flag":
            out[f"{column}_is_outlier"] = outside.fillna(False)
        elif outlier_mode == "clip":
            out[column] = values.clip(bounds.lower, bounds.upper)
            if column == "area_sqft" and "area_marla" in out:
                out["area_marla"] = out[column] / SQFT_PER_MARLA
        else:
            keep &= ~outside.fillna(False)

    return out.loc[keep].reset_index(drop=True)


def save_processed_dataset(
    df: pd.DataFrame,
    filename: str = DEFAULT_CLEANED_FILENAME,
    processed_dir: Path | str = PROCESSED_DATA_DIR,
) -> Path:
    target_dir = Path(processed_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / filename
    with NamedTemporaryFile(dir=target_dir, suffix=".tmp", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        df.to_csv(temporary_path, index=False)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean residential sale listings.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    source.add_argument("--download", action="store_true", help="Use KaggleHub.")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args()

    try:
        raw_dir = download_raw_dataset() if args.download else args.raw_dir
        raw = load_raw_dataset(raw_dir=raw_dir)
        cleaned, audit = clean_raw_dataset(raw)
        if cleaned.empty:
            raise ValueError(
                "No valid residential sale listings remain after cleaning."
            )
        path = save_processed_dataset(cleaned, processed_dir=args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(pd.DataFrame(audit).to_string(index=False))
    print(f"Saved {len(cleaned):,} listings to {path}")


if __name__ == "__main__":
    main()
