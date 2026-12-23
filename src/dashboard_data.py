"""Artifact readers and input preparation shared by the dashboard."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.data_loader import PROJECT_ROOT
from src.feature_engineering import FEATURE_COLUMNS
from src.prediction import METADATA_FILENAME, PRODUCTION_FILENAME, load_production_model
from src.preprocessing import SQFT_PER_UNIT

MODELS = PROJECT_ROOT / "models"
METADATA_PATH = MODELS / METADATA_FILENAME
MODEL_PATH = MODELS / PRODUCTION_FILENAME
MARKET_PATH = PROJECT_ROOT / "reports/dashboard/market_summary.json"
METRICS_PATH = PROJECT_ROOT / "reports/metrics/model_optimization.json"
TRAINING_PATH = PROJECT_ROOT / "reports/metrics/training_cv.json"
AREA_UNITS = {"sq ft": "sqft", "sq yd": "sqyd", "Marla": "marla", "Kanal": "kanal"}
HISTORICAL_NOTICE = (
    "The model was trained on property listings from August 2018 to August 2019. "
    "Estimates reflect historical asking prices from that period. "
    "Verified current market prices and official appraisals require separate evidence."
)
MODEL_NAMES = {
    "linear_pkr_baseline": "Multiple Linear Regression",
    "knn_historical_configuration": "KNN Regression",
    "histogram_boosting_gamma": "Histogram Gradient Boosting",
}


class ArtifactError(ValueError):
    """A missing or incompatible local dashboard artifact."""


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Could not read {path.name}.") from error
    if not isinstance(value, dict):
        raise ArtifactError(f"{path.name} must contain a JSON object.")
    return value


def load_metadata(path: Path = METADATA_PATH) -> dict:
    data = read_json(path)
    try:
        if (
            tuple(data["required_input_features"]) == FEATURE_COLUMNS
            and data["artifact"]["filename"] == PRODUCTION_FILENAME
            and data["prediction_units"] == "PKR"
            and data["configuration"]["algorithm"] == "HistGradientBoostingRegressor"
            and data["configuration"]["parameters"]["loss"] == "gamma"
            and data["artifact"]["bytes"] > 0
            and all(
                math.isfinite(data["internal_assessment"][key])
                for key in ("mae_pkr", "rmse_pkr", "r2")
            )
        ):
            return data
    except (KeyError, TypeError):
        pass
    raise ArtifactError("The production metadata does not match the dashboard schema.")


def load_model(path: Path, metadata: dict):
    try:
        if (
            path.name != PRODUCTION_FILENAME
            or path.stat().st_size != metadata["artifact"]["bytes"]
            or file_digest(path) != metadata["artifact"]["sha256"]
        ):
            raise ArtifactError(
                "The production model does not match its saved metadata."
            )
        if version("scikit-learn") != metadata["versions"]["scikit-learn"]:
            raise ArtifactError(
                "The production model requires the scikit-learn version in requirements.txt."
            )
        return load_production_model(path)
    except ArtifactError:
        raise
    except Exception as error:
        raise ArtifactError("Could not load the verified production model.") from error


def load_market(path: Path, metadata: dict) -> dict:
    data = read_json(path)
    try:
        if (
            data["version"] != 1
            or data["model_sha256"] != metadata["artifact"]["sha256"]
        ):
            raise ValueError("Version or model hash mismatch")
        if (
            not data["catalog"]
            or not data["price_bands"]
            or not data["area_bands_sqft"]
        ):
            raise ValueError("Empty catalog or bands")
        for entry in data["catalog"].values():
            if (
                not entry["neighborhoods"]
                or not entry["property_types"]
                or "Residential Plot" in entry["property_types"]
            ):
                raise ValueError("Unexpected valuation options")
        if not any(
            row["city"] is None and row["property_type"] is None
            for row in data["markets"]
        ):
            raise ValueError("Missing overall market")
        for row in data["markets"]:
            if row["listings"] < 0 or len(row["price_counts"]) not in (
                0,
                len(data["price_bands"]),
            ):
                raise ValueError("Invalid market summary")
            for metric in ("median_pkr", "median_pkr_per_sqft"):
                value = row[metric]
                if value is not None and (not math.isfinite(value) or value <= 0):
                    raise ValueError("Invalid market median")
            if any(
                count is not None and count != 0 and count < data["min_public_count"]
                for count in row["price_counts"]
            ):
                raise ValueError("Unapproved distribution counts")
            if any(
                count < data["min_public_count"]
                for _, _, count in row["area_price_counts"]
            ):
                raise ValueError("Unapproved density counts")
        first = date.fromisoformat(data["first_listing_date"])
        last = date.fromisoformat(data["last_listing_date"])
        if first > last or any(
            low <= 0 or high < low
            for _, _, low, high in data["training_area_ranges_sqft"]
        ):
            raise ValueError("Invalid listing period or training area ranges")
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError(
            "The dashboard market summary does not match the approved schema."
        ) from error
    return data


def load_performance(
    report_path: Path, training_path: Path, metadata: dict
) -> tuple[dict, list[dict]]:
    report, training = read_json(report_path), read_json(training_path)
    try:
        if (
            report["production_model"]["model"] != metadata["model"]
            or report["production_model"]["artifact"]["sha256"]
            != metadata["artifact"]["sha256"]
            or report["internal_assessment"][metadata["model"]]
            != metadata["internal_assessment"]
        ):
            raise ValueError("Metric provenance mismatch")
        sizes = {
            "linear_pkr_baseline": training["models"]["linear_regression"]["bytes"],
            "knn_historical_configuration": training["models"]["knn_regressor"][
                "bytes"
            ],
            metadata["model"]: metadata["artifact"]["bytes"],
        }
        rows = []
        for key, name in MODEL_NAMES.items():
            internal = report["internal_assessment"][key]
            rows.append(
                {
                    "name": name,
                    "selected": key == metadata["model"],
                    "cv_rmse": report["development_candidates"][key][
                        "mean_fold_rmse_pkr"
                    ],
                    "mae": internal["mae_pkr"],
                    "rmse": internal["rmse_pkr"],
                    "r2": internal["r2"],
                    "bytes": sizes[key],
                }
            )
        return report["protocol"], rows
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError(
            "The optimization report does not match the production metadata."
        ) from error


def market_segment(
    data: dict, city: str | None = None, property_type: str | None = None
) -> dict:
    return next(
        (
            row
            for row in data["markets"]
            if (row["city"], row["property_type"]) == (city, property_type)
        ),
        {
            "listings": 0,
            "median_pkr": None,
            "median_pkr_per_sqft": None,
            "price_counts": [],
            "area_price_counts": [],
        },
    )


def to_sqft(area: float | None, unit: str) -> float:
    if area is None or isinstance(area, bool) or not math.isfinite(area) or area <= 0:
        raise ValueError("Enter a property area greater than zero.")
    if unit not in AREA_UNITS:
        raise ValueError("Choose one of the supported area units.")
    result = area * SQFT_PER_UNIT[AREA_UNITS[unit]]
    if not math.isfinite(result):
        raise ValueError("The converted area is too large.")
    return result


def property_inputs(
    catalog: dict,
    city: str,
    neighborhood: str,
    property_type: str,
    area: float | None,
    unit: str,
    bedrooms: int | None,
    baths: int | None,
) -> pd.DataFrame:
    city_options = catalog.get(city, {})
    if neighborhood not in city_options.get("neighborhoods", ()):
        raise ValueError("Choose a supported neighborhood for the selected city.")
    if property_type not in city_options.get("property_types", ()):
        raise ValueError("Choose a supported property type for the selected city.")
    return pd.DataFrame(
        [[city, neighborhood, property_type, to_sqft(area, unit), bedrooms, baths]],
        columns=list(FEATURE_COLUMNS),
    )


def format_currency(value: float) -> str:
    if value >= 1e7:
        return f"PKR {value / 1e7:,.2f} crore"
    if value >= 1e5:
        return f"PKR {value / 1e5:,.2f} lakh"
    return f"PKR {value:,.0f}"
