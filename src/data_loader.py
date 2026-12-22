from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

RAW_DATA_DIR = Path("data/raw")
DEFAULT_RAW_FILENAME = "Property.csv"
ENGINEERED_RAW_FILENAME = "Property_with_Feature_Engineering.csv"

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

AREA_PATTERN = re.compile(r"^\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(.*?)\s*$")


def resolve_raw_path(
    filename: str = DEFAULT_RAW_FILENAME,
    raw_dir: Path | str = RAW_DATA_DIR,
) -> Path:
    base_dir = Path(raw_dir)
    candidate = base_dir / filename
    if candidate.exists():
        return candidate
    if not base_dir.is_absolute():
        repo_candidate = Path(__file__).resolve().parents[1] / base_dir / filename
        if repo_candidate.exists():
            return repo_candidate
    return candidate


def detect_delimiter(file_path: Path | str) -> str:
    path = Path(file_path)
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        sample = handle.readline()
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        return ";" if sample.count(";") > sample.count(",") else ","


def load_raw_dataset(
    filename: str = DEFAULT_RAW_FILENAME,
    raw_dir: Path | str = RAW_DATA_DIR,
    sep: str | None = None,
) -> pd.DataFrame:
    file_path = resolve_raw_path(filename=filename, raw_dir=raw_dir)
    if not file_path.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {file_path}")
    delimiter = sep if sep is not None else detect_delimiter(file_path)
    return pd.read_csv(file_path, sep=delimiter, low_memory=False)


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


def parse_area_diagnostics(series: pd.Series) -> dict[str, Any]:
    missing_count = int(series.isna().sum())
    non_null = series.dropna().astype(str)
    numeric_values: list[float] = []
    units: list[str] = []
    unparseable_samples: list[str] = []
    unparseable_count = 0

    for raw in non_null:
        match = AREA_PATTERN.match(raw)
        if not match:
            unparseable_count += 1
            if len(unparseable_samples) < 5:
                unparseable_samples.append(raw)
            continue
        num_str, unit_str = match.group(1).replace(",", ""), match.group(2)
        try:
            value = float(num_str)
        except ValueError:
            unparseable_count += 1
            if len(unparseable_samples) < 5:
                unparseable_samples.append(raw)
            continue
        if not unit_str:
            unparseable_count += 1
            if len(unparseable_samples) < 5:
                unparseable_samples.append(raw)
            continue
        numeric_values.append(value)
        units.append(unit_str)

    numeric_series = pd.Series(numeric_values, dtype="float64")
    unit_series = pd.Series(units, dtype="object")
    return {
        "missing_count": missing_count,
        "unparseable_count": unparseable_count,
        "unparseable_samples": unparseable_samples,
        "zero_or_negative_count": int((numeric_series <= 0).sum()),
        "negative_count": int((numeric_series < 0).sum()),
        "unit_counts": unit_series.value_counts().to_dict(),
        "case_normalized_unit_counts": unit_series.str.strip().str.lower().value_counts().to_dict(),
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
    columns: Sequence[str] = ("province_name", "city", "property_type", "purpose", "location"),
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


def safe_sample(
    df: pd.DataFrame,
    n: int = 5,
    excluded_columns: Sequence[str] = SENSITIVE_COLUMNS,
) -> pd.DataFrame:
    keep_cols = [col for col in df.columns if col not in set(excluded_columns)]
    return df[keep_cols].head(n)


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
    dup_excluding_id_url = (
        int(df.duplicated(subset=[c for c in df.columns if c not in {"property_id", "page_url"}]).sum())
        if {"property_id", "page_url"}.intersection(df.columns)
        else None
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
        "area_diagnostics": (
            parse_area_diagnostics(df["area"]) if "area" in df.columns else {"present": False}
        ),
        "date_summary": summarize_dates(df),
        "categorical_distributions": summarize_categoricals(df),
        "formatting_issues": summarize_formatting_issues(df),
    }
