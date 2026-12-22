from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd

PROCESSED_DATA_DIR = Path("data/processed")
DEFAULT_CLEANED_FILENAME = "cleaned_properties.csv"

SQFT_PER_UNIT: dict[str, float] = {
    "marla": 272.25,
    "kanal": 5445.0,
    "sq. yd.": 9.0,
    "sq yd": 9.0,
    "sqyd": 9.0,
    "sq. ft.": 1.0,
    "sq ft": 1.0,
    "sqft": 1.0,
    "sq. m.": 10.7639,
    "sq m": 10.7639,
    "acre": 43560.0,
}

MARLA_PER_SQFT = 1.0 / 272.25

SENSITIVE_DROP_COLUMNS: tuple[str, ...] = ("agency", "agent", "page_url")

RESIDENTIAL_PROPERTY_TYPES: frozenset[str] = frozenset(
    {
        "house",
        "flat",
        "upper portion",
        "lower portion",
        "room",
        "farm house",
        "penthouse",
        "residential plot",
        "plot",
    }
)

PLOT_PROPERTY_TYPES: frozenset[str] = frozenset(
    {
        "residential plot",
        "plot",
        "plot file",
        "plot form",
    }
)

EXCLUDED_PROPERTY_TYPES: frozenset[str] = frozenset(
    {
        "commercial plot",
        "office",
        "shop",
        "warehouse",
        "factory",
        "building",
        "agricultural land",
        "industrial land",
    }
)

PAKISTAN_LAT_BOUNDS: tuple[float, float] = (23.5, 37.5)
PAKISTAN_LON_BOUNDS: tuple[float, float] = (60.5, 77.5)
MAX_PLAUSIBLE_BATHS = 20

AREA_REGEX = re.compile(r"^\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(.*?)\s*$")
MULTISPACE_REGEX = re.compile(r"\s+")

DEFAULT_NUMERIC_IMPUTE_COLS: tuple[str, ...] = (
    "bedrooms",
    "baths",
    "latitude",
    "longitude",
)
DEFAULT_CATEGORICAL_IMPUTE_COLS: tuple[str, ...] = (
    "city",
    "province_name",
    "location",
    "property_type",
)


@dataclass(frozen=True)
class IQRBounds:
    q1: float
    q3: float
    iqr: float
    lower: float
    upper: float
    multiplier: float

    def to_dict(self) -> dict[str, float]:
        return {
            "q1": round(self.q1, 4),
            "q3": round(self.q3, 4),
            "iqr": round(self.iqr, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "multiplier": self.multiplier,
        }


@dataclass(frozen=True)
class PreprocessingParams:
    numeric_medians: dict[str, float] = field(default_factory=dict)
    categorical_modes: dict[str, str] = field(default_factory=dict)
    iqr_bounds: dict[str, IQRBounds] = field(default_factory=dict)
    iqr_multiplier: float = 1.5
    city_coord_medians: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_medians": self.numeric_medians,
            "categorical_modes": self.categorical_modes,
            "iqr_multiplier": self.iqr_multiplier,
            "iqr_bounds": {col: b.to_dict() for col, b in self.iqr_bounds.items()},
        }


def _normalize_whitespace(series: pd.Series) -> pd.Series:
    cleaned = series.astype("string").str.strip()
    return cleaned.str.replace(MULTISPACE_REGEX, " ", regex=True)


def parse_single_area_to_sqft(value: Any) -> tuple[float | None, str | None]:
    if pd.isna(value):
        return None, None
    match = AREA_REGEX.match(str(value))
    if not match:
        return None, None
    num_text = match.group(1).replace(",", "")
    unit_key = MULTISPACE_REGEX.sub(" ", match.group(2).strip().lower())
    factor = SQFT_PER_UNIT.get(unit_key)
    if factor is None:
        return None, None
    try:
        numeric = float(num_text)
    except ValueError:
        return None, None
    return numeric * factor, unit_key


def drop_sensitive_columns(
    df: pd.DataFrame,
    columns: Sequence[str] = SENSITIVE_DROP_COLUMNS,
) -> pd.DataFrame:
    to_drop = [col for col in columns if col in df.columns]
    return df.drop(columns=to_drop).copy()


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def remove_reposted_duplicates(
    df: pd.DataFrame,
    ignore_columns: Sequence[str] = ("property_id", "page_url"),
) -> pd.DataFrame:
    ignore = set(ignore_columns)
    subset = [col for col in df.columns if col not in ignore]
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)


def standardize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("city", "province_name", "location", "property_type", "purpose"):
        if col in out.columns:
            out[col] = _normalize_whitespace(out[col])
    if "city" in out.columns:
        out["city"] = out["city"].str.title()
    if "province_name" in out.columns:
        out["province_name"] = out["province_name"].str.title()
    if "property_type" in out.columns:
        out["property_type"] = out["property_type"].str.title()
    if "purpose" in out.columns:
        out["purpose"] = out["purpose"].str.title()
    return out


def convert_area_to_sqft(df: pd.DataFrame, area_col: str = "area") -> pd.DataFrame:
    out = df.copy()
    parsed = out[area_col].map(parse_single_area_to_sqft)
    out["area_sqft"] = pd.to_numeric(parsed.map(lambda pair: pair[0]), errors="coerce")
    out["area_marla"] = out["area_sqft"] * MARLA_PER_SQFT
    out["area_unit"] = parsed.map(lambda pair: pair[1])
    return out


def filter_residential_for_sale(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    mask = pd.Series(True, index=out.index)
    if "purpose" in out.columns:
        mask &= out["purpose"].str.lower() == "for sale"
    if "property_type" in out.columns:
        prop_lower = out["property_type"].str.lower()
        mask &= prop_lower.isin(RESIDENTIAL_PROPERTY_TYPES)
        mask &= ~prop_lower.isin(EXCLUDED_PROPERTY_TYPES)
    return out.loc[mask].reset_index(drop=True)


def filter_invalid_price_and_area(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["area_sqft"] = pd.to_numeric(out["area_sqft"], errors="coerce")
    mask = (
        out["price"].notna()
        & (out["price"] > 0)
        & out["area_sqft"].notna()
        & (out["area_sqft"] > 0)
    )
    return out.loc[mask].reset_index(drop=True)


def handle_room_counts(
    df: pd.DataFrame,
    max_baths: int = MAX_PLAUSIBLE_BATHS,
) -> pd.DataFrame:
    out = df.copy()
    is_plot = (
        out["property_type"].str.lower().isin(PLOT_PROPERTY_TYPES)
        if "property_type" in out.columns
        else pd.Series(False, index=out.index)
    )
    for col in ("bedrooms", "baths"):
        if col not in out.columns:
            continue
        numeric = pd.to_numeric(out[col], errors="coerce").astype("float64")
        non_plot = ~is_plot
        numeric.loc[non_plot & (numeric <= 0)] = float("nan")
        if col == "baths":
            numeric.loc[non_plot & (numeric > max_baths)] = float("nan")
        numeric.loc[is_plot] = 0.0
        out[col] = numeric
    return out


def clean_coordinates(
    df: pd.DataFrame,
    lat_bounds: tuple[float, float] = PAKISTAN_LAT_BOUNDS,
    lon_bounds: tuple[float, float] = PAKISTAN_LON_BOUNDS,
) -> pd.DataFrame:
    out = df.copy()
    if {"latitude", "longitude"}.issubset(out.columns):
        lat = pd.to_numeric(out["latitude"], errors="coerce")
        lon = pd.to_numeric(out["longitude"], errors="coerce")
        invalid = ~lat.between(*lat_bounds) | ~lon.between(*lon_bounds)
        out["latitude"] = lat.mask(invalid)
        out["longitude"] = lon.mask(invalid)
    return out


def normalize_date_column(df: pd.DataFrame, column: str = "date_added") -> pd.DataFrame:
    out = df.copy()
    if column in out.columns:
        parsed = pd.to_datetime(out[column], format="%m-%d-%Y", errors="coerce")
        out[column] = parsed.dt.strftime("%Y-%m-%d")
    return out


def clean_raw_dataset(
    df: pd.DataFrame,
    drop_reposted: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    audit: list[dict[str, Any]] = []

    def record(step: str, before: int, after: int, note: str = "") -> None:
        audit.append(
            {
                "step": step,
                "rows_before": before,
                "rows_after": after,
                "rows_removed": before - after,
                "note": note,
            }
        )

    out = drop_sensitive_columns(df)
    record("drop_sensitive_columns", len(df), len(out), "Dropped agency, agent, page_url")

    before = len(out)
    out = remove_exact_duplicates(out)
    record("remove_exact_duplicates", before, len(out))

    before = len(out)
    out = standardize_text_columns(out)
    record("standardize_text_columns", before, len(out), "Trimmed, collapsed spaces, normalized casing")

    before = len(out)
    out = convert_area_to_sqft(out)
    record("convert_area_to_sqft", before, len(out), "1 Marla = 272.25 sq ft, 1 Kanal = 5445 sq ft")

    before = len(out)
    out = filter_residential_for_sale(out)
    record("filter_residential_for_sale", before, len(out), "Kept For Sale residential/plot types only")

    before = len(out)
    out = filter_invalid_price_and_area(out)
    record("filter_invalid_price_and_area", before, len(out), "Removed null/non-positive price or area_sqft")

    if drop_reposted:
        before = len(out)
        out = remove_reposted_duplicates(out)
        record(
            "remove_reposted_duplicates",
            before,
            len(out),
            "Deduplicated identical listings across different property_id values",
        )

    before = len(out)
    out = handle_room_counts(out)
    record(
        "handle_room_counts",
        before,
        len(out),
        "Plot beds/baths set to 0; non-plot <=0 and baths>20 set to NaN for train-only imputation",
    )

    before = len(out)
    out = clean_coordinates(out)
    record(
        "clean_coordinates",
        before,
        len(out),
        "Out-of-bounds Pakistan lat/lon set to NaN for train-only imputation",
    )

    before = len(out)
    out = normalize_date_column(out)
    record("normalize_date_column", before, len(out), "Normalized date_added to ISO YYYY-MM-DD")

    return out, audit


def compute_iqr_bounds(series: pd.Series, multiplier: float = 1.5) -> IQRBounds:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        raise ValueError("Cannot compute IQR bounds on an empty series.")
    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return IQRBounds(
        q1=q1,
        q3=q3,
        iqr=iqr,
        lower=lower,
        upper=upper,
        multiplier=multiplier,
    )


def fit_preprocessing_params(
    train_df: pd.DataFrame,
    numeric_cols: Sequence[str] = DEFAULT_NUMERIC_IMPUTE_COLS,
    categorical_cols: Sequence[str] = DEFAULT_CATEGORICAL_IMPUTE_COLS,
    iqr_columns: Sequence[str] = ("price", "area_sqft"),
    iqr_multiplier: float = 1.5,
) -> PreprocessingParams:
    is_plot = (
        train_df["property_type"].str.lower().isin(PLOT_PROPERTY_TYPES)
        if "property_type" in train_df.columns
        else pd.Series(False, index=train_df.index)
    )
    medians: dict[str, float] = {}
    for col in numeric_cols:
        if col not in train_df.columns:
            continue
        source = train_df.loc[~is_plot, col] if col in {"bedrooms", "baths"} else train_df[col]
        numeric = pd.to_numeric(source, errors="coerce").dropna()
        if not numeric.empty:
            medians[col] = float(numeric.median())

    modes: dict[str, str] = {}
    for col in categorical_cols:
        if col not in train_df.columns:
            continue
        mode_vals = train_df[col].dropna().mode()
        modes[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else "Unknown"

    city_coord_medians: dict[str, dict[str, float]] = {}
    if {"city", "latitude", "longitude"}.issubset(train_df.columns):
        grouped = train_df.groupby("city")[["latitude", "longitude"]].median()
        for city_name, row in grouped.iterrows():
            entry: dict[str, float] = {}
            if pd.notna(row["latitude"]):
                entry["latitude"] = float(row["latitude"])
            if pd.notna(row["longitude"]):
                entry["longitude"] = float(row["longitude"])
            if entry:
                city_coord_medians[str(city_name)] = entry

    iqr_bounds: dict[str, IQRBounds] = {}
    for col in iqr_columns:
        if col in train_df.columns:
            iqr_bounds[col] = compute_iqr_bounds(train_df[col], multiplier=iqr_multiplier)

    return PreprocessingParams(
        numeric_medians=medians,
        categorical_modes=modes,
        iqr_bounds=iqr_bounds,
        iqr_multiplier=iqr_multiplier,
        city_coord_medians=city_coord_medians,
    )


def apply_fitted_preprocessing(
    df: pd.DataFrame,
    params: PreprocessingParams,
    outlier_mode: Literal["filter", "clip", "flag", "none"] = "filter",
) -> pd.DataFrame:
    out = df.copy()

    for col, mode_val in params.categorical_modes.items():
        if col in out.columns:
            out[col] = out[col].fillna(mode_val)

    if {"city", "latitude", "longitude"}.issubset(out.columns):
        for col in ("latitude", "longitude"):
            missing = out[col].isna()
            if missing.any():
                mapped = out.loc[missing, "city"].map(
                    lambda c: params.city_coord_medians.get(str(c), {}).get(col)
                )
                out.loc[missing, col] = mapped

    is_plot = (
        out["property_type"].str.lower().isin(PLOT_PROPERTY_TYPES)
        if "property_type" in out.columns
        else pd.Series(False, index=out.index)
    )
    for col, median_val in params.numeric_medians.items():
        if col not in out.columns:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if col in {"bedrooms", "baths"}:
            out.loc[is_plot, col] = 0.0
            out.loc[~is_plot & out[col].isna(), col] = median_val
        else:
            out[col] = out[col].fillna(median_val)

    if outlier_mode == "none" or not params.iqr_bounds:
        return out.reset_index(drop=True)

    keep_mask = pd.Series(True, index=out.index)
    for col, bounds in params.iqr_bounds.items():
        if col not in out.columns:
            continue
        low = max(0.0, bounds.lower)
        high = bounds.upper
        is_outlier = (out[col] < low) | (out[col] > high)
        if outlier_mode == "flag":
            out[f"{col}_is_outlier"] = is_outlier
        elif outlier_mode == "clip":
            out[col] = out[col].clip(lower=low, upper=high)
        elif outlier_mode == "filter":
            keep_mask &= ~is_outlier
        else:
            raise ValueError(f"Unsupported outlier_mode: {outlier_mode}")

    if outlier_mode == "filter":
        out = out.loc[keep_mask]
    return out.reset_index(drop=True)


def save_processed_dataset(
    df: pd.DataFrame,
    filename: str = DEFAULT_CLEANED_FILENAME,
    processed_dir: Path | str = PROCESSED_DATA_DIR,
) -> Path:
    target_dir = Path(processed_dir)
    if not target_dir.is_absolute() and not target_dir.exists():
        target_dir = Path(__file__).resolve().parents[1] / target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / filename
    df.to_csv(output_path, index=False)
    return output_path
