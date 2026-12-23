"""Build the dashboard's public aggregates from the verified local snapshot."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.dashboard_data import MARKET_PATH, METADATA_PATH, file_digest, read_json
from src.data_loader import PROJECT_ROOT
from src.feature_engineering import split_listings
from src.prediction import load_production_model
from src.preprocessing import DEFAULT_CLEANED_FILENAME, PROCESSED_DATA_DIR

PRICE_BREAKS = [0, 2.5e6, 5e6, 1e7, 2e7, 3e7, 5e7, 1e8, 2e8, np.inf]
PRICE_BANDS = [
    "<25 lakh",
    "25–50 lakh",
    "50 lakh–1 cr",
    "1–2 cr",
    "2–3 cr",
    "3–5 cr",
    "5–10 cr",
    "10–20 cr",
    "20 cr+",
]
AREA_BREAKS = [0, 500, 1000, 1500, 2500, 4000, 7000, 12000, np.inf]
AREA_BANDS = [
    "<500",
    "500–999",
    "1,000–1,499",
    "1,500–2,499",
    "2,500–3,999",
    "4,000–6,999",
    "7,000–11,999",
    "12,000+",
]
MIN_PUBLIC_COUNT = 10
TRAINING_RANGE_MINIMUM = 30
LOCALITY_ACRONYMS = re.compile(r"\b(?:dha|kda|cda|wapda|ptv)\b", re.IGNORECASE)


def summarize_market(
    frame: pd.DataFrame, city: str | None, property_type: str | None
) -> dict:
    segment = {
        "city": city,
        "property_type": property_type,
        "listings": len(frame),
        "median_pkr": None,
        "median_pkr_per_sqft": None,
        "price_counts": [],
        "area_price_counts": [],
    }
    if len(frame) < MIN_PUBLIC_COUNT:
        return segment
    segment["median_pkr"] = round(float(frame["price"].median()), 2)
    segment["median_pkr_per_sqft"] = round(
        float((frame["price"] / frame["area_sqft"]).median()), 2
    )
    prices = frame["price_band"].value_counts().reindex(PRICE_BANDS, fill_value=0)
    segment["price_counts"] = [
        int(count) if count == 0 or count >= MIN_PUBLIC_COUNT else None
        for count in prices
    ]
    joint = frame.groupby(["area_band", "price_band"], observed=True).size()
    segment["area_price_counts"] = [
        [str(area), str(price), int(count)]
        for (area, price), count in joint.items()
        if count >= MIN_PUBLIC_COUNT
    ]
    return segment


def build_dashboard_data(data_path: Path, output: Path) -> None:
    source = PROJECT_ROOT / "reports/metrics/model_optimization.json"
    data_hash = file_digest(data_path)
    if data_hash != read_json(source)["dataset_sha256"]:
        raise ValueError("The cleaned CSV must match the production model's snapshot.")
    metadata = read_json(METADATA_PATH)
    filename = METADATA_PATH.parent / metadata["artifact"]["filename"]
    if file_digest(filename) != metadata["artifact"]["sha256"]:
        raise ValueError("The production pipeline does not match its metadata.")
    model = load_production_model(filename)
    fitted = model.named_steps["features"]
    encoders = fitted.named_steps["columns"].named_transformers_
    trained_cities, trained_types = encoders["category"].categories_
    trained_neighborhoods = set(encoders["neighborhood"].categories_[0])

    listings = pd.read_csv(data_path)
    training, _ = split_listings(listings)
    if len(training) != metadata["training_rows"]:
        raise ValueError(
            "The training partition size does not match production metadata."
        )

    normalized = fitted.named_steps["normalize"].transform(training)
    city_options = {}
    for city in sorted(training["city"].unique()):
        if city.casefold() not in trained_cities:
            continue
        rows = training.loc[training["city"] == city]
        locations = normalized.loc[rows.index, "location"].value_counts()
        types = sorted(
            kind
            for kind in rows["property_type"].unique()
            if kind.casefold() in trained_types and kind != "Residential Plot"
        )
        city_options[city] = {
            "neighborhoods": [
                LOCALITY_ACRONYMS.sub(
                    lambda match: match.group().upper(),
                    label.split(" / ", 1)[1].title(),
                )
                for label, count in locations.items()
                if count >= MIN_PUBLIC_COUNT
                and label in trained_neighborhoods
                and " / " in label
            ],
            "property_types": types,
        }

    ranges = []
    for (city, kind), group in training.groupby(["city", "property_type"]):
        if len(group) >= TRAINING_RANGE_MINIMUM:
            low, high = group["area_sqft"].quantile([0.05, 0.95])
            ranges.append([city, kind, round(low / 25) * 25, round(high / 25) * 25])

    listings["price_band"] = pd.cut(
        listings["price"], PRICE_BREAKS, labels=PRICE_BANDS, right=False
    )
    listings["area_band"] = pd.cut(
        listings["area_sqft"], AREA_BREAKS, labels=AREA_BANDS, right=False
    )
    markets = [summarize_market(listings, None, None)]
    markets.extend(
        summarize_market(group, city, None) for city, group in listings.groupby("city")
    )
    markets.extend(
        summarize_market(group, None, kind)
        for kind, group in listings.groupby("property_type")
    )
    markets.extend(
        summarize_market(group, city, kind)
        for (city, kind), group in listings.groupby(["city", "property_type"])
    )
    bundle = {
        "version": 1,
        "source_sha256": data_hash,
        "model_sha256": metadata["artifact"]["sha256"],
        "first_listing_date": listings["date_added"].min(),
        "last_listing_date": listings["date_added"].max(),
        "min_public_count": MIN_PUBLIC_COUNT,
        "price_bands": PRICE_BANDS,
        "area_bands_sqft": AREA_BANDS,
        "catalog": city_options,
        "training_area_ranges_sqft": ranges,
        "markets": markets,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=PROCESSED_DATA_DIR / DEFAULT_CLEANED_FILENAME
    )
    parser.add_argument("--output", type=Path, default=MARKET_PATH)
    args = parser.parse_args()
    build_dashboard_data(args.data, args.output)


if __name__ == "__main__":
    main()
