from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_RAW_FILENAME = "Property.csv"
ENGINEERED_RAW_FILENAME = "Property_with_Feature_Engineering.csv"
DATASET_HANDLE = "huzzefakhan/zameencom-property-data-pakistan"

SENSITIVE_COLUMNS: tuple[str, ...] = ("agency", "agent", "page_url")

EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    "property_id",
    "location_id",
    "page_url",
    "property_type",
    "price",
    "location",
    "city",
    "province_name",
    "latitude",
    "longitude",
    "baths",
    "area",
    "purpose",
    "bedrooms",
    "date_added",
    "agency",
    "agent",
)

REQUIRED_RAW_COLUMNS = tuple(
    column for column in EXPECTED_RAW_COLUMNS if column not in SENSITIVE_COLUMNS
)
AREA_PATTERN = re.compile(
    r"^\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)"
    r"\s*([A-Za-z][A-Za-z.\s]*)\s*$"
)


def download_raw_dataset() -> Path:
    """Return KaggleHub's cache directory for the public dataset."""
    try:
        from kagglehub import dataset_download
    except ModuleNotFoundError as error:
        if error.name != "kagglehub":
            raise
        raise ValueError(
            'Install KaggleHub with: python -m pip install "kagglehub>=1,<2"'
        ) from error

    directory = Path(dataset_download(DATASET_HANDLE))
    if not (directory / DEFAULT_RAW_FILENAME).is_file():
        raise FileNotFoundError(f"{DEFAULT_RAW_FILENAME} not found in {directory}")
    return directory


def detect_delimiter(file_path: Path | str) -> str:
    path = Path(file_path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.readline()
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error as error:
        raise ValueError(f"Could not identify the CSV delimiter in {path}") from error


def load_raw_dataset(
    filename: str = DEFAULT_RAW_FILENAME,
    raw_dir: Path | str = RAW_DATA_DIR,
    sep: str | None = None,
) -> pd.DataFrame:
    file_path = Path(raw_dir) / filename
    if not file_path.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {file_path}")
    delimiter = sep if sep is not None else detect_delimiter(file_path)
    if len(delimiter) == 1:
        with file_path.open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle, delimiter=delimiter), [])
        if len(header) != len(set(header)):
            raise ValueError(f"Repeated column names in {file_path}")
    df = pd.read_csv(file_path, sep=delimiter, low_memory=False)
    if filename == DEFAULT_RAW_FILENAME:
        require_raw_columns(df)
    return df


def require_raw_columns(df: pd.DataFrame) -> None:
    if not df.columns.is_unique:
        raise ValueError("Raw data contains repeated column names.")
    missing = sorted(set(REQUIRED_RAW_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Raw data is missing required columns: {', '.join(missing)}")


def validate_schema(
    df: pd.DataFrame,
    expected_columns: Sequence[str] = EXPECTED_RAW_COLUMNS,
) -> dict[str, Any]:
    actual = list(df.columns)
    expected = list(expected_columns)
    expected_set = set(expected)
    actual_set = set(actual)
    missing = [col for col in expected if col not in actual_set]
    extra = [col for col in actual if col not in expected_set]
    return {
        "is_valid": len(missing) == 0 and len(extra) == 0,
        "expected_columns": expected,
        "actual_columns": actual,
        "missing_columns": missing,
        "extra_columns": extra,
    }


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.isna().sum()
    pcts = (counts / len(df) * 100.0) if len(df) > 0 else counts.astype(float)
    summary = pd.DataFrame(
        {
            "missing_count": counts.astype(int),
            "missing_pct": pcts.round(4),
        }
    )
    return summary.sort_values(by=["missing_count", "missing_pct"], ascending=False)


def parse_area(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    parts = series.astype("string").str.extract(AREA_PATTERN)
    values = pd.to_numeric(parts[0].str.replace(",", "", regex=False), errors="coerce")
    return values, parts[1].str.strip()


def parse_area_diagnostics(series: pd.Series) -> dict[str, Any]:
    values, units = parse_area(series)
    unparseable = series.notna() & values.isna()
    return {
        "missing_count": int(series.isna().sum()),
        "unparseable_count": int(unparseable.sum()),
        "unparseable_samples": series[unparseable].head().tolist(),
        "zero_or_negative_count": int(values.le(0).sum()),
        "negative_count": int(values.lt(0).sum()),
        "unit_counts": units.value_counts().to_dict(),
        "case_normalized_unit_counts": units.str.casefold().value_counts().to_dict(),
    }


def summarize_formatting_issues(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    issues: dict[str, dict[str, int]] = {}
    object_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        values = df[col].dropna().astype(str)
        whitespace_count = int((values != values.str.strip()).sum())
        empty_string_count = int((values.str.strip() == "").sum())
        double_space_count = int(values.str.contains(r"\s{2,}", regex=True).sum())
        if whitespace_count or empty_string_count or double_space_count:
            issues[col] = {
                "leading_trailing_whitespace": whitespace_count,
                "blank_string": empty_string_count,
                "multiple_spaces": double_space_count,
            }
    return issues


def summarize_numeric_column(df: pd.DataFrame, column: str) -> dict[str, Any]:
    if column not in df.columns:
        return {"present": False}
    raw = df[column]
    numeric = pd.to_numeric(raw, errors="coerce")
    non_numeric_count = int(raw.notna().sum() - numeric.notna().sum())
    return {
        "present": True,
        "missing_count": int(raw.isna().sum()),
        "non_numeric_count": non_numeric_count,
        "zero_count": int((numeric == 0).sum()),
        "negative_count": int((numeric < 0).sum()),
        "zero_or_negative_count": int((numeric <= 0).sum()),
        "min": None if numeric.dropna().empty else float(numeric.min()),
        "median": None if numeric.dropna().empty else float(numeric.median()),
        "max": None if numeric.dropna().empty else float(numeric.max()),
    }


def summarize_dates(df: pd.DataFrame, column: str = "date_added") -> dict[str, Any]:
    if column not in df.columns:
        return {"present": False}
    parsed = pd.to_datetime(df[column], format="%m-%d-%Y", errors="coerce")
    valid = parsed.dropna()
    return {
        "present": True,
        "missing_count": int(df[column].isna().sum()),
        "invalid_count": int(df[column].notna().sum() - valid.shape[0]),
        "min_date": None if valid.empty else valid.min().strftime("%Y-%m-%d"),
        "max_date": None if valid.empty else valid.max().strftime("%Y-%m-%d"),
        "unique_dates": int(valid.nunique()),
    }


def summarize_categoricals(
    df: pd.DataFrame,
    columns: Sequence[str] = (
        "province_name",
        "city",
        "property_type",
        "purpose",
        "location",
    ),
    top_n: int = 15,
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for col in columns:
        if col not in df.columns:
            continue
        series = df[col]
        vc = series.value_counts(dropna=False)
        summaries[col] = {
            "unique_count": int(series.nunique(dropna=True)),
            "top_values": {
                ("<NA>" if pd.isna(k) else str(k)): int(v)
                for k, v in vc.head(top_n).items()
            },
        }
    return summaries


def inspect_dataset(
    df: pd.DataFrame,
    expected_columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    schema = (
        validate_schema(df, expected_columns=expected_columns)
        if expected_columns is not None
        else validate_schema(df)
    )
    missing_df = summarize_missing_values(df)
    dup_property_id = (
        int(df.duplicated(subset=["property_id"]).sum())
        if "property_id" in df.columns
        else None
    )
    listing_columns = df.columns.difference(["property_id", "page_url"], sort=False)
    dup_excluding_id_url = None
    if 0 < len(listing_columns) < len(df.columns):
        dup_excluding_id_url = int(df.duplicated(subset=listing_columns).sum())
    area_diagnostics = (
        parse_area_diagnostics(df["area"])
        if "area" in df.columns
        else {"present": False}
    )
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "schema_validation": schema,
        "missing_values": missing_df,
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_property_ids": dup_property_id,
        "duplicate_rows_excluding_id_and_url": dup_excluding_id_url,
        "price_summary": summarize_numeric_column(df, "price"),
        "bedrooms_summary": summarize_numeric_column(df, "bedrooms"),
        "baths_summary": summarize_numeric_column(df, "baths"),
        "latitude_summary": summarize_numeric_column(df, "latitude"),
        "longitude_summary": summarize_numeric_column(df, "longitude"),
        "area_diagnostics": area_diagnostics,
        "date_summary": summarize_dates(df),
        "categorical_distributions": summarize_categoricals(df),
        "formatting_issues": summarize_formatting_issues(df),
    }
